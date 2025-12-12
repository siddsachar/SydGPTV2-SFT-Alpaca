import torch
import math
import os
from modules.Loss import calc_batch_loss
from modules.Generate import generate_sample_text

def train_model_v2(model, training_dataloader, validation_dataloader, optimizer, device,
                   num_epochs, evaluation_frequency, start_context,
                   tokenizer, checkpoint_interval, total_steps_per_epoch, warmup_steps, initial_lr, peak_lr, min_lr):
    
    training_losses, validation_losses, total_tokens_processed, learning_rates = [], [], [], []
    total_tokens_processed, global_step = 0, -1
    total_training_steps = num_epochs * total_steps_per_epoch
    lr_increment = (peak_lr - initial_lr) / warmup_steps

    for epoch in range(num_epochs):
        model.train()
        for batch in training_dataloader:
            optimizer.zero_grad()
            global_step += 1
            if global_step < warmup_steps:
                lr = initial_lr + global_step * lr_increment
            else:
                progress = (global_step - warmup_steps) / (total_training_steps - warmup_steps)
                lr = min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
                learning_rates.append(lr)
                loss = calc_batch_loss(batch[0], batch[1], model, device)
                loss.backward()

                if global_step >= warmup_steps:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm = 1.0)
                
                optimizer.step()
                training_losses.append(loss.item())
                total_tokens_processed += (batch[0] != -100).sum().item()
                print(f"Epoch {epoch + 1}, Step {global_step}: Tokens Processed = {total_tokens_processed}, Training Loss = {loss.item()}")

            if global_step >= evaluation_frequency and global_step % evaluation_frequency == 0:
                model.eval()
                val_batch = next(iter(validation_dataloader))
                with torch.no_grad():
                    val_loss = calc_batch_loss(val_batch[0], val_batch[1], model, device)
                validation_losses.append(val_loss.item())
                print(f"--- Evaluation at Epoch {epoch + 1}, Step {global_step}: Validation Loss = {val_loss.item()} ---")
                generate_sample_text(model, tokenizer, device, start_context)
                model.train()
            
            if global_step >= checkpoint_interval and global_step % checkpoint_interval == 0:
                base_ckpt = "autosave_ckpt1_sydsgpt_v2_164m_sft_model_optimizer.pth"
                prev1_ckpt = "autosave_ckpt1_prev1_sydsgpt_v2_164m_sft_model_optimizer.pth"

                try:
                    if os.path.exists(prev1_ckpt):
                        os.remove(prev1_ckpt)
                except Exception:
                    pass

                try:
                    if os.path.exists(base_ckpt):
                        os.replace(base_ckpt, prev1_ckpt)
                except Exception:
                    pass

                torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()}, base_ckpt)
                print(f"Checkpoint saved (rotating): {base_ckpt} | prev1 -> {prev1_ckpt}")


    return training_losses, validation_losses, total_tokens_processed, learning_rates

