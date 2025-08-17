Schema-R1基本思路

1. 基于200条闭源大模型生成的数据(包含多项输入,target schmea, 思维链)SFT训练
2. 基于三种奖励进行(format reward, reasoning length reward, schema linking reward)进行GRPO训练

训练加入回溯机制:

1. 在第一步微调的输入中加入"摘要上下文"
2. 第二步GRPO可以优化schema linking的奖励,原奖励仅基于预测与真值的匹配度,可新增"与回溯提取的公共schema  元素匹配"的奖励项
3. 原推理长度奖励仅控制 token 数量，结合回溯的 SQL 骨架后，可将 “推理过程是否匹配骨架逻辑” 作为长度优化的辅助标准