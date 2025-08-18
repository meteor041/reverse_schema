数据处理:

``` python
python3 src/utils/merge.py
```

启动vLLM服务:

``` python
CUDA_VISIBLE_DEVICES=0,1 trl vllm-serve --model /home/taocy/lxy/Schema-R1/model/Qwen2.5-0.5B-Instruct --tensor-parallel-size 2 --dtype=half
```

``` python
python3 src/eval/basic.py --model_path=/home/taocy/lxy/Schema-R1/model/Qwen2.5-0.5B-Instruct --file_path=data/merged_data.csv --log_path=output/log.txt
```