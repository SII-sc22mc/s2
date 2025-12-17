import torch
import numpy as np
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel


def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    mask_num = mask_index.sum(dim=1, keepdim=True)

    base = mask_num // steps
    remainder = mask_num % steps

    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1

    return num_transfer_tokens

def get_num_transfer_tokens_sch(mask_index, steps,schedule=None,schedule_kwargs=None):
    '''
    In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
    Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
    the expected number of tokens transitioned at each step should be consistent.

    This function is designed to precompute the number of tokens that need to be transitioned at each step.
    '''
    if schedule is None:
        return get_num_transfer_tokens(mask_index,steps)
    if schedule_kwargs is None:
        schedule_kwargs = {}
   
    mask_num = mask_index.sum(dim=1, keepdim=True)
    steps = int(min(steps,mask_num[0]))
    t = torch.linspace(0, 1, steps+1)
    # at least one sample per step
    if schedule =='logit_normal':
      sigmas = sigmoid_normal_cdf(t)
    elif schedule =='shift':
      sigmas = logit_normal_schedule(schedule_kwargs.get('shift',3),t)
    elif schedule == 'cosine':
        sigmas = cosine_schedule(t)
    else:
      sigmas = t
    sigmas = sigmas.to(mask_num.device)
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64)
    
    for i in range(mask_num.size(0)):
      # print(sigmas.shape)
      sigmas_sample = (sigmas*mask_num[i]).to(torch.int64)
      # print(sigmas_sample)
      sigmas_sample = sigmas_sample[1:]-sigmas_sample[:-1]
      # print(sigmas_sample)
      # fix detal
      sigmas_sample = torch.clamp(sigmas_sample,1,None) # should only increase
      delta = sigmas_sample.sum() - mask_num[i]
    #   breakpoint()
      assert delta>=0
      j = 0
      
      while delta > 0:
        j = j % len(sigmas_sample) 
        if sigmas_sample[j] == 1:
          j += 1
          continue
        
        delta -= 1
        sigmas_sample[j] -= 1
        j += 1
    #   breakpoint()
      assert sigmas_sample.sum()==mask_num[i]
      num_transfer_tokens[i] = sigmas_sample#.to(torch.int64)
    return num_transfer_tokens.flip(-1)

def linear(y):
    return y

def cosine_schedule(x):
    """
    Cosine schedule mapping [0, 1] -> [1, 0]
    """
    x = np.clip(x, 0, 1)
    return 1-0.5 * (1 + np.cos(np.pi * x))

def sigmoid_normal_cdf(y):
    # y must be in (0, 1)
    logit_y = torch.log(y / (1 - y))
    return 0.5 * (1 + torch.erf(logit_y / torch.sqrt(torch.tensor(2.0))))
def logit_normal_schedule(shift,sigmas):
    # shift = 1 / shift
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    return sigmas
import os
DEBUG_PRINT_OUTPUT = os.environ.get('DEBUG_PRINT_OUTPUT',False)
@ torch.no_grad()
def generate(model, prompt=None, steps=None, max_new_tokens=128, block_length=2, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336,inputs_embeds=None, position_ids=None,attention_mask=None,
              tokenizer=None,
                verbose=False,
                step_per_block=None,
                prefix_lm=True,
                schedule=None,
                schedule_kwargs=None,
                draft_tokens=None,
                step_ratio=None,
             **kwargs):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
    '''
    assert inputs_embeds is not None
    assert max_new_tokens % block_length == 0
    
    
    # 1. 构造一个 长度等于 inputs_embeds 的全0 张量
    bsz, seq_len = inputs_embeds.shape[:2]
    # prompt = torch.full((bsz, seq_len), 0, dtype=torch.long).to(model.device)  
    
    
    # 2. 把input_embeds(prefix部分)算出来缓存
    prefix_kv = model(None, input_embeddings=inputs_embeds, use_cache=True).attn_key_values
    
    
    # 3. 构造出来步长（step_len）的 mask toksns
    x = torch.full((bsz, block_length), mask_id, dtype=torch.long).to(model.device)
    # prompt = torch.full((bsz, 0), 0, dtype=torch.long).to(model.device)
    mask_cache = model.transformer.wte(x)
    
    inputs_embeds_curr = None
    # 4. 每个处理block_length个
    stop_id = 126348
    steps = max_new_tokens // block_length

    

    generated_ids = None  # (B, t) 逐步增长
    # mask_cache 可以放循环外（推荐）
    x_mask = torch.full((bsz, block_length), mask_id, dtype=torch.long, device=model.device)
    mask_cache = model.transformer.wte(x_mask)  # (B, block_length, D)

    for step in range(steps):
        # 1) 组装“已生成 + 当前mask”的输入 embedding（注意：只在生成段做，不动 prefix）
        if generated_ids is None:
            gen_embeds = None
            inputs_embeds_curr = mask_cache                          # (B, block_length, D)
        else:
            gen_embeds = model.transformer.wte(generated_ids)        # (B, t, D)
            inputs_embeds_curr = torch.cat([gen_embeds, mask_cache], dim=1)  # (B, t+block_length, D)

        # 2) 用固定 prefix_kv 作为 past，只 forward 一次得到 logits
        out = model(None,input_embeddings=inputs_embeds_curr,past_key_values=prefix_kv,use_cache=False)
        logits = out.logits  # (B, t+block_length, V)

        # 3) 只取最后 block_length 个位置（当前mask对应的位置）
        logits_block = logits[:, -block_length:, :]  # (B, block_length, V)

        # 4) 得到当前 block 的 x0（最大 id）
        if temperature and temperature > 0:
            logits_with_noise = add_gumbel_noise(logits_block, temperature=temperature)
            x0_block = torch.argmax(logits_with_noise, dim=-1)  # (B, block_length)
        else:
            x0_block = torch.argmax(logits_block, dim=-1)       # (B, block_length)

        # 5) append：之前生成的 id 永远不改
        if generated_ids is None:
            generated_ids = x0_block
        else:
            generated_ids = torch.cat([generated_ids, x0_block], dim=1)  # (B, t+block_length)

        # 6) stop 截断：从左到右截到第一个 stop（含 stop）
        # 这里仍按 bsz=1 写；bsz>1 需要逐样本处理
        if (x0_block == stop_id).any():
            all_ids = generated_ids
            stop_pos = (all_ids[0] == stop_id).nonzero(as_tuple=False)[0].item()
            return all_ids[:, :stop_pos + 1]

    return generated_ids








def main():
    device = 'cuda'

    model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)

    prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?"

    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    m = [{"role": "user", "content": prompt}, ]
    prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)

    input_ids = tokenizer(prompt)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)

    out = generate(model, input_ids, steps=128, gen_length=128, block_length=32, temperature=0., cfg_scale=0., remasking='low_confidence')
    print(tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=True)[0])
    generate(model, input_ids, steps=128, gen_length=128, block_length=32, temperature=0., cfg_scale=0., remasking='low_confidence')
   

if __name__ == '__main__':
    main()