import torch

def text_to_tokens(text, tokenizer):
    tokens = torch.tensor(tokenizer.encode(text)).unsqueeze(0)
    return tokens

def tokens_to_text(tokens, tokenizer):
    text = tokenizer.decode(tokens.squeeze(0).tolist())
    return text

def generate_sample_text(model, tokenizer, device, start_context, context_size = 2048):
    input_tokens = text_to_tokens(start_context, tokenizer).to(device)
    with torch.no_grad():
        generated_tokens = generate(model, input_tokens, 100, context_size)
    generated_text = tokens_to_text(generated_tokens, tokenizer)
    print(f"Generated Text: {generated_text}".replace("\n", " "))

def generate(model, input_tokens, max_new_tokens, context_size, temperature = 1.0, top_k = None, eos_id = None):
    for _ in range(max_new_tokens):
        input_context = input_tokens[:, -context_size:]
        with torch.no_grad():
            logits = model(input_context)
            logits = logits[:, -1, :]
            if top_k is not None:
                top_k_logits, _ = torch.topk(logits, top_k)
                min_top_k_logit = top_k_logits[:, -1]
                logits = torch.where(logits < min_top_k_logit, torch.tensor(float('-inf')).to(logits.device), logits)
            if temperature > 0.0:
                logits = logits / temperature
                probs = torch.softmax(logits, dim = -1)
                next_token = torch.multinomial(probs, num_samples = 1)
            else:
                next_token = torch.argmax(logits, dim = -1, keepdim = True)
            if next_token == eos_id:
                break
            input_tokens = torch.cat((input_tokens, next_token), dim = 1)
    return input_tokens