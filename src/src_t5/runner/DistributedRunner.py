from runner.SingleRunner import SingleRunner
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AdamW, get_linear_schedule_with_warmup
import torch.distributed as dist
import logging
from tqdm import tqdm
from utils import utils
import torch
import utils.generation_trie as gt
import utils.evaluate as evaluate
from torch.utils.data.distributed import DistributedSampler
from data.TestDataset import TestDataset
from torch.utils.data import DataLoader
from processor.Collator import Collator, TestCollator
import time
import numpy as np
import random

import pdb

class DistributedRunner(SingleRunner):
    
    def __init__(self, model, tokenizer, train_loader, valid_loader, device, args, rank):
        super().__init__(model, tokenizer, train_loader, valid_loader, device, args)
        self.rank = rank
        self.model = DDP(self.model, device_ids=[self.args.gpu], find_unused_parameters=True)
        

    def train(self):
        
        self.model.zero_grad()
        train_losses = []
        valid_losses = [] # Load from checkpoint if resuming
        best_epoch = -1   # Load from checkpoint if resuming
        start_epoch = 0   # Load from checkpoint if resuming
        
        # --- NEW: Check if resuming from checkpoint ---
        if self.args.load and 'checkpoint' in self.args.model_path and os.path.isfile(self.args.model_path):
             if self.rank == 0:
                 logging.info(f"Attempting to load checkpoint from {self.args.model_path}")
             # Load the entire checkpoint dictionary
             # Ensure map_location is set correctly for distributed loading
             checkpoint = torch.load(self.args.model_path, map_location=self.device) 
             # Load model state (already handled by main.py's load_model, but good practice to check)
             # self.model.module.load_state_dict(checkpoint['model_state_dict']) 
             self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
             self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
             start_epoch = checkpoint['epoch'] # Start from the NEXT epoch
             best_epoch = checkpoint.get('best_epoch', -1) # Use .get for backward compatibility
             valid_losses = checkpoint.get('valid_losses', []) # Use .get for backward compatibility
             if self.rank == 0:
                logging.info(f"Resuming training from epoch {start_epoch + 1}")
        # --- END NEW ---
                
        if self.test_before_train > 0 and start_epoch == 0: # Only test before train if NOT resuming
            self.test()
        
        # --- MODIFIED: Adjust loop to start from correct epoch ---
        for epoch in range(start_epoch, self.args.epochs):
            if self.rank == 0:
                logging.info(f"Start training for epoch {epoch+1}")
                
            dist.barrier()
            # (Rest of the data regeneration/reconstruction logic remains the same)
            # ...

            self.train_loader.sampler.set_epoch(epoch)
            dist.barrier()
            
            self.model.train()
            losses = []
            
            # (The main training loop per batch remains the same)
            # ... [for batch in tqdm(self.train_loader): ... loss.backward()... optimizer.step() etc.] ...
            
            if self.rank == 0:
                train_epoch_loss = sum(losses)/len(losses)
                train_losses.append(train_epoch_loss)
                logging.info(f"The average training loss for epoch {epoch+1} is {train_epoch_loss}")
            
            # --- Validation Logic (Mostly Unchanged) ---
            if self.valid_select > 0:
                if self.rank == 0:
                    logging.info(f"Start validation for epoch {epoch+1}")
                # (Validation loop remains the same)
                # ... [self.model.eval()... with torch.no_grad(): ... for batch in tqdm(self.valid_loader): ... ] ...

                if self.rank == 0:
                    valid_epoch_loss = sum(losses)/len(losses)
                    valid_losses.append(valid_epoch_loss)
                    logging.info(f"The average valid loss for epoch {epoch+1} is {valid_epoch_loss}")

                    # --- Save BEST model based on validation ---
                    if not valid_losses or valid_epoch_loss <= min(valid_losses): # Check if list is empty or new min
                        logging.info(f"The minimal validation loss so far.")
                        best_epoch = epoch + 1
                        # Save only the model weights to the final model path
                        torch.save(self.model.module.state_dict(), self.args.model_path)
                        logging.info(f"Save the current best model to {self.args.model_path}")
            
            # --- Test during epoch logic (Unchanged) ---
            if self.test_epoch > 0:
                 if (epoch + 1) % self.test_epoch == 0:
                     self.model.eval()
                     self.test()

            # --- NEW: Save Checkpoint After Each Epoch ---
            if self.rank == 0:
                checkpoint_dir = os.path.join(self.args.checkpoint_dir, self.args.log_name) # Use log_name for unique subfolder
                if not os.path.exists(checkpoint_dir):
                    os.makedirs(checkpoint_dir)
                
                # Consistent checkpoint naming
                epoch_checkpoint_filename = f"{self.args.log_name}_epoch_{epoch+1}.pt" 
                epoch_checkpoint_path = os.path.join(checkpoint_dir, epoch_checkpoint_filename)
                
                # Save comprehensive state
                checkpoint_data = {
                    'epoch': epoch + 1, # Save epoch number that just finished
                    'model_state_dict': self.model.module.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'best_epoch': best_epoch, 
                    'valid_losses': valid_losses 
                }
                torch.save(checkpoint_data, epoch_checkpoint_path)
                logging.info(f"Saved checkpoint for epoch {epoch+1} to {epoch_checkpoint_path}")
            # --- End of New Checkpoint Code ---

            dist.barrier() # Ensure all processes sync before next epoch

        # --- Final Logging (Unchanged) ---
        if self.valid_select > 0:
            if self.rank == 0:
                logging.info(f"The best validation occurred at Epoch {best_epoch}")
        # If no validation, the last epoch's model is saved implicitly by the final checkpoint save
        # (The original final save here is redundant if checkpoints are saved every epoch)
        # else:
        #     if self.rank == 0:
        #         torch.save(self.model.module.state_dict(), self.args.model_path)
        #         logging.info(f"Save the final model from epoch {self.args.epochs} to {self.args.model_path}")
        
        return

            
    def get_testloader(self):
        self.testloaders = []
        datasets = self.args.datasets.split(',')
        tasks = self.args.tasks.split(',')
        if self.test_filtered > 0:
            collator = TestCollator(self.tokenizer)
        else:
            collator = Collator(self.tokenizer)
        for dataset in datasets:
            for task in tasks:
                
                testdata = TestDataset(self.args, dataset, task)
                test_sampler = DistributedSampler(testdata)
                testloader = DataLoader(dataset=testdata, sampler=test_sampler, batch_size=self.args.eval_batch_size, collate_fn=collator, shuffle=False)
                self.testloaders.append(testloader)
                
    def test(self, path=None):
        self.model.eval()
        if path:
            self.model.module.load_state_dict(torch.load(path, map_location=self.device))
        for loader in self.testloaders:
            if self.test_filtered > 0:
                if self.test_filtered_batch > 0:
                    self.test_dataset_task_filtered_batch(loader)
                else:
                    assert self.args.eval_batch_size == 1
                    self.test_dataset_task_filtered(loader)
            else:
                self.test_dataset_task(loader)
    
    def test_dataset_task_filtered_batch(self, testloader):
        if self.rank == 0:
            logging.info(f'testing filtered {testloader.dataset.dataset} dataset on {testloader.dataset.task} task')
        test_total = 0
        with torch.no_grad():
            candidates = set(testloader.dataset.all_items)
            candidate_trie = gt.Trie(
                [
                    [0] + self.tokenizer.encode(f"{testloader.dataset.dataset} item_{candidate}")
                    for candidate in candidates
                ]
                )
            prefix_allowed_tokens = gt.prefix_allowed_tokens_fn(candidate_trie)
            
            metrics_res = np.array([0.0] * len(self.metrics))
            for batch in tqdm(testloader):
                input_ids = batch[0].to(self.device)
                attn = batch[1].to(self.device)
                whole_input_ids = batch[2].to(self.device)
                output_ids = batch[3].to(self.device)
                output_attention = batch[4].to(self.device)
                user_idx = batch[5]
                
                
                
                prediction = self.model.module.generate(
                        input_ids=input_ids,
                        attention_mask=attn,
                        whole_word_ids=whole_input_ids,
                        max_length=30,
                        prefix_allowed_tokens_fn=prefix_allowed_tokens,
                        num_beams=self.generate_num + testloader.dataset.max_positive,
                        num_return_sequences=self.generate_num + testloader.dataset.max_positive,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                
                prediction_ids = prediction["sequences"]
                prediction_scores = prediction["sequences_scores"]
                
                gold_sents = self.tokenizer.batch_decode(
                    output_ids, skip_special_tokens=True
                )
                generated_sents = self.tokenizer.batch_decode(
                    prediction_ids, skip_special_tokens=True
                )
                
                rel_results = evaluate.rel_results_filtered(testloader.dataset.positive, testloader.dataset.id2user, user_idx.detach().cpu().numpy(), \
                                                            self.generate_num+testloader.dataset.max_positive, \
                                                            generated_sents, gold_sents, prediction_scores, self.generate_num)
                
                test_total += len(rel_results)
                
                metrics_res += evaluate.get_metrics_results(rel_results, self.metrics)
                
            dist.barrier()
            metrics_res = torch.tensor(metrics_res).to(self.device)
            test_total = torch.tensor(test_total).to(self.device)
            dist.all_reduce(metrics_res, op=dist.ReduceOp.SUM)
            dist.all_reduce(test_total, op=dist.ReduceOp.SUM)
            
            metrics_res /= test_total
            
            if self.rank == 0:
                for i in range(len(self.metrics)):
                    logging.info(f'{self.metrics[i]}: {metrics_res[i]}')
    
    def test_dataset_task_filtered(self, testloader):
        if self.rank == 0:
            logging.info(f'testing filtered {testloader.dataset.dataset} dataset on {testloader.dataset.task} task')
        test_total = 0
        with torch.no_grad():
            candidates = set(testloader.dataset.all_items)
            
            
            metrics_res = np.array([0.0] * len(self.metrics))
            for batch in tqdm(testloader):
                input_ids = batch[0].to(self.device)
                attn = batch[1].to(self.device)
                whole_input_ids = batch[2].to(self.device)
                output_ids = batch[3].to(self.device)
                output_attention = batch[4].to(self.device)
                user_idx = int(batch[5][0])
                positive = testloader.dataset.positive[testloader.dataset.id2user[user_idx]]
                
                user_candidate = candidates - positive
                
                candidate_trie = gt.Trie(
                [
                    [0] + self.tokenizer.encode(f"{testloader.dataset.dataset} item_{candidate}")
                    for candidate in user_candidate
                ]
                )
                prefix_allowed_tokens = gt.prefix_allowed_tokens_fn(candidate_trie)
                
                prediction = self.model.module.generate(
                        input_ids=input_ids,
                        attention_mask=attn,
                        whole_word_ids=whole_input_ids,
                        max_length=30,
                        prefix_allowed_tokens_fn=prefix_allowed_tokens,
                        num_beams=self.generate_num,
                        num_return_sequences=self.generate_num,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                
                prediction_ids = prediction["sequences"]
                prediction_scores = prediction["sequences_scores"]
                
                gold_sents = self.tokenizer.batch_decode(
                    output_ids, skip_special_tokens=True
                )
                generated_sents = self.tokenizer.batch_decode(
                    prediction_ids, skip_special_tokens=True
                )
                
                rel_results = evaluate.rel_results(generated_sents, gold_sents, prediction_scores, self.generate_num)
                
                test_total += len(rel_results)
                
                metrics_res += evaluate.get_metrics_results(rel_results, self.metrics)
                
            dist.barrier()
            metrics_res = torch.tensor(metrics_res).to(self.device)
            test_total = torch.tensor(test_total).to(self.device)
            dist.all_reduce(metrics_res, op=dist.ReduceOp.SUM)
            dist.all_reduce(test_total, op=dist.ReduceOp.SUM)
            
            metrics_res /= test_total
            
            if self.rank == 0:
                for i in range(len(self.metrics)):
                    logging.info(f'{self.metrics[i]}: {metrics_res[i]}')
            
    def test_dataset_task(self, testloader):
        if self.rank == 0:
            logging.info(f'testing {testloader.dataset.dataset} dataset on {testloader.dataset.task} task')
        test_total = 0
        with torch.no_grad():
            candidates = testloader.dataset.all_items
            candidate_trie = gt.Trie(
                [
                    [0] + self.tokenizer.encode(f"{testloader.dataset.dataset} item_{candidate}")
                    for candidate in candidates
                ]
            )
            prefix_allowed_tokens = gt.prefix_allowed_tokens_fn(candidate_trie)
            
            metrics_res = np.array([0.0] * len(self.metrics))
            for batch in tqdm(testloader):
                input_ids = batch[0].to(self.device)
                attn = batch[1].to(self.device)
                whole_input_ids = batch[2].to(self.device)
                output_ids = batch[3].to(self.device)
                output_attention = batch[4].to(self.device)
                
                prediction = self.model.module.generate(
                        input_ids=input_ids,
                        attention_mask=attn,
                        whole_word_ids=whole_input_ids,
                        max_length=50,
                        prefix_allowed_tokens_fn=prefix_allowed_tokens,
                        num_beams=self.generate_num,
                        num_return_sequences=self.generate_num,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )
                
                prediction_ids = prediction["sequences"]
                prediction_scores = prediction["sequences_scores"]
                
                gold_sents = self.tokenizer.batch_decode(
                    output_ids, skip_special_tokens=True
                )
                generated_sents = self.tokenizer.batch_decode(
                    prediction_ids, skip_special_tokens=True
                )
                
                rel_results = evaluate.rel_results(generated_sents, gold_sents, prediction_scores, self.generate_num)
                
                test_total += len(rel_results)
                
                metrics_res += evaluate.get_metrics_results(rel_results, self.metrics)
                
            dist.barrier()
            metrics_res = torch.tensor(metrics_res).to(self.device)
            test_total = torch.tensor(test_total).to(self.device)
            dist.all_reduce(metrics_res, op=dist.ReduceOp.SUM)
            dist.all_reduce(test_total, op=dist.ReduceOp.SUM)
            
            metrics_res /= test_total
            
            if self.rank == 0:
                for i in range(len(self.metrics)):
                    logging.info(f'{self.metrics[i]}: {metrics_res[i]}')
                    
