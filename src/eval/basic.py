from vllm import LLM, SamplingParams
from transformers import AutoTokenizer, AutoModelForCausalLM
import json, os, shutil, re, random, io, requests, ctypes, sys, time, struct
from datasets import load_dataset,load_from_disk
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"

import argparse
import atexit
import pandas as pd

parser = argparse.ArgumentParser(description="Schema linking evaluation")
parser.add_argument("--model_path", type=str, required=True, help="Path to the model")
parser.add_argument("--file_path", type=str, required=True, help="CSV input file path")
parser.add_argument("--log_path", type=str, default=None, help="Path to write logs (stdout/stderr redirected)")
args = parser.parse_args()

# 日志输出位置（可选）
if args.log_path:
    log_dir = os.path.dirname(args.log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    log_file = open(args.log_path, "w", encoding="utf-8")
    atexit.register(log_file.close)
    sys.stdout = log_file
    sys.stderr = log_file

file_path = args.file_path
df = pd.read_csv(file_path)

model_path = args.model_path
num_pre_Q = 1

sampling_params = SamplingParams(n=num_pre_Q, temperature=0.4, max_tokens=2048)
vllm_gen = LLM(model=model_path, gpu_memory_utilization=0.9, dtype="float16")
tokenizer = AutoTokenizer.from_pretrained(model_path)

system_prompt = """
You are a Schema linking assistant. Your task is to select appropriate table names and corresponding column names from the database in <database>...</database> based on the user's question in <question>...</question>. 
<answer>\n###Tables: (Related Table);\n###Columns: (Related Columns from Tables);\n</answer> 
"""
print(system_prompt)

def make_user_prompt(question, database_schema):
    return f"<question>{question}</question>\n<database>{database_schema}</database>"

def gen_answers(prompts):
    tip_text = []
    for x in prompts:
        tip_text.append(tokenizer.apply_chat_template([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": x}], tokenize=False, add_generation_prompt=True))
    voutputs = vllm_gen.generate(tip_text, sampling_params, use_tqdm=False)
    answers = [];  ans_token_ids = []
    for v in voutputs:
        for z in v.outputs: 
            answers.append(z.text)
            ans_token_ids.append(z.token_ids)
    return answers, ans_token_ids

# from tqdm import tqdm
sample_list = []
correct_list = []
for index, row in tqdm(df.iterrows(), total=len(df)):
    correct_list.append(row["target_schema"])
    user_prompt = [make_user_prompt(row["question"],row["database_schema"])]
#     print(user_prompt)
#     print("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<message_end>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    response = gen_answers(user_prompt)[0][0]
    sample_list.append(response)
    if index % 100 ==0 :
        print(response)
        print(row["target_schema"])
        print("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<next>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        
print("len(sample_list) = " + str(len(sample_list)))
print("len(correct_list) = " + str(len(correct_list)))
print(correct_list[0])

import pandas as pd
write_dict = {}
write_dict["sample"] = sample_list
write_dict["correct"] = correct_list

csv_filename = 'SFT_only.csv'
# 将字典转换为 DataFrame
df = pd.DataFrame(write_dict)
 
# 写入 CSV 文件
df.to_csv(csv_filename, index=False)
 
print(f"字典已成功写入到 {csv_filename}")

def check_socore_label(ground_truth ,answer):

    # get ground truth      
    ground_truth_tables_match = re.search(r'Tables:\s*(.*?);', ground_truth)
    ground_truth_columns_match = re.search(r'Columns:\s*(.*?);', ground_truth)
    
    truth_tables = set(ground_truth_tables_match.group(1).split(', ')) if ground_truth_tables_match else set()
    truth_columns = set([col.strip() for col in ground_truth_columns_match.group(1).split(', ')]) if ground_truth_columns_match else set()
    
    truth_tables = {s.lower() for s in truth_tables}
    truth_columns = {s.lower() for s in truth_columns}
    
    tables_match =  re.search(r'Tables:\s*(.*?);', answer)
    columns_match = re.search(r'Columns:\s*(.*?);', answer)
    pre_tables = set(tables_match.group(1).split(', ')) if tables_match else set()
    pre_columns = set([col.strip() for col in columns_match.group(1).split(', ')]) if columns_match else set()
    
    pre_tables = {s.lower() for s in pre_tables}
    pre_columns = {s.lower() for s in pre_columns}

    table_format_len = len(truth_tables - (truth_tables - pre_tables))
    column_format_len = len(truth_columns - (truth_columns - pre_columns))
    
    
    table_format_acc =  table_format_len / len(truth_tables)
    column_format_acc =  column_format_len / len(truth_columns)
    
   
    return table_format_acc, column_format_acc

def strict_format_label(ground_truth ,answer):

    # get ground truth      
    ground_truth_tables_match = re.search(r'Tables:\s*(.*?);', ground_truth)
    ground_truth_columns_match = re.search(r'Columns:\s*(.*?);', ground_truth)
    
    truth_tables = set(ground_truth_tables_match.group(1).split(', ')) if ground_truth_tables_match else set()
    truth_columns = set([col.strip() for col in ground_truth_columns_match.group(1).split(', ')]) if ground_truth_columns_match else set()
    
    
    tables_match =  re.search(r'Tables:\s*(.*?);', answer)
    columns_match = re.search(r'Columns:\s*(.*?);', answer)
    pre_tables = set(tables_match.group(1).split(', ')) if tables_match else set()
    pre_columns = set([col.strip() for col in columns_match.group(1).split(', ')]) if columns_match else set()
    
    table_format = 0
    column_format = 0
    if pre_tables ==  truth_tables:
        table_format = 1
    
    if pre_columns ==  truth_columns:
        column_format = 1
   
    return table_format, column_format

table_acc_list = []
columns_acc_list = []
for index in range(len(sample_list)):
#     print(correct_list[index])
#     print(sample_list[index])
#     print("++++++++++++++++++++++++++++++++")
#     break
    table_format_reward, column_format_reward = check_socore_label(correct_list[index],sample_list[index])
    print("table_format_reward:",table_format_reward)
    print("column_format_reward:",column_format_reward)
    table_acc_list.append(table_format_reward)
    columns_acc_list.append(column_format_reward)
    print("+++++++++++++++++++++++++++")
#     gen_len_reward(sample_list[index])

print("avg_table_format:",np.sum(table_acc_list)/len(table_acc_list))
print("avg_column_format:",np.sum(columns_acc_list)/len(columns_acc_list))

table_format_list = []
column_format_list = []
for index in range(len(sample_list)):
#     print(correct_list[index])
#     print(sample_list[index])
#     print("++++++++++++++++++++++++++++++++")
#     break
    table_format, column_format = strict_format_label(correct_list[index],sample_list[index])
    print("table_format:",table_format)
    print("column_format:",column_format)
    table_format_list.append(table_format)
    column_format_list.append(column_format)
    print("+++++++++++++++++++++++++++")
#     gen_len_reward(sample_list[index])

print("avg_table_format:",np.sum(table_format_list)/len(table_format_list))
print("avg_column_format:",np.sum(column_format_list)/len(column_format_list))

def get_Table_columns(ground_truth ,answer):
    ground_truth_tables_match = re.search(r'Tables:\s*(.*?);', ground_truth)
    ground_truth_columns_match = re.search(r'Columns:\s*(.*?);', ground_truth)

    truth_tables = set(ground_truth_tables_match.group(1).split(', ')) if ground_truth_tables_match else set()
    truth_columns = set([col.strip() for col in ground_truth_columns_match.group(1).split(', ')]) if ground_truth_columns_match else set()
    truth_tables = {s.lower() for s in truth_tables}
    truth_columns = {s.lower() for s in truth_columns}

    tables_match =  re.search(r'Tables:\s*(.*?);', answer)
    columns_match = re.search(r'Columns:\s*(.*?);', answer)
    pre_tables = set(tables_match.group(1).split(', ')) if tables_match else set()
    pre_columns = set([col.strip() for col in columns_match.group(1).split(', ')]) if columns_match else set()
    pre_tables = {s.lower() for s in pre_tables}
    pre_columns = {s.lower() for s in pre_columns}
    return truth_tables, truth_columns, pre_tables, pre_columns

total_samples = len(sample_list)

table_total_accuracy = 0
table_filtered_accuracy = 0
table_total_precision = 0
table_total_recall = 0


columns_total_accuracy = 0
columns_filtered_accuracy = 0
columns_total_precision = 0
columns_total_recall = 0


for index in range(len(sample_list)):
#     print(correct_list[index])
#     print(sample_list[index])
#     print("++++++++++++++++++++++++++++++++")
#     break
    precision = 0
    recall = 0
    truth_tables, truth_columns, pre_tables, pre_columns = get_Table_columns(correct_list[index],sample_list[index])
    if set(pre_tables) == set(truth_tables):
        table_total_accuracy += 1
    table_true_positives = len(set(pre_tables) & set(truth_tables))
    table_false_positives = len(set(pre_tables) - set(truth_tables))
    table_false_negatives = len(set(truth_tables) - set(pre_tables))
    
    if table_true_positives == len(truth_tables):
        table_filtered_accuracy += 1
    
    if len(pre_tables) > 0:
        precision = table_true_positives / (table_true_positives + table_false_positives)
        recall = table_true_positives / (table_true_positives + table_false_negatives)
    
    table_total_precision += precision
    table_total_recall += recall
    
    ########################cloumns####################################
    precision = 0
    recall = 0
    if set(pre_columns) == set(truth_columns):
        columns_total_accuracy += 1
    columns_true_positives = len(set(pre_columns) & set(truth_columns))
    columns_false_positives = len(set(pre_columns) - set(truth_columns))
    columns_false_negatives = len(set(truth_columns) - set(pre_columns))
    
    if columns_true_positives == len(truth_columns):
        columns_filtered_accuracy += 1
    
    if len(pre_columns) > 0:
        precision = columns_true_positives / (columns_true_positives + columns_false_positives)
        recall = columns_true_positives / (columns_true_positives + columns_false_negatives)
    
    columns_total_precision += precision
    columns_total_recall += recall
    
avg_precision = table_total_accuracy / total_samples
avg_recall = table_total_recall / total_samples

# Calculate total accuracy
accuracy = table_total_accuracy / total_samples
filtered_accuracy = table_filtered_accuracy / total_samples

print("Total Accuracy:", accuracy)
print("Filtered Accuracy:", filtered_accuracy)
print("Average Precision:", avg_precision)
print("Average Recall:", avg_recall)

# Calculate average precision and recall
avg_precision = columns_total_accuracy / total_samples
avg_recall = columns_total_recall / total_samples

# Calculate total accuracy
accuracy = columns_total_accuracy / total_samples
filtered_accuracy = columns_filtered_accuracy / total_samples

print("Total Accuracy:", accuracy)
print("Filtered Accuracy:", filtered_accuracy)
print("Average Precision:", avg_precision)
print("Average Recall:", avg_recall)