# Mini-GPT 单机预训练

在项目根目录运行 training.benchmark 并传入输出 JSON 路径。training.train 接受 Pilot 或 Base、唯一的运行目录和 --benchmark 路径，另可用 --resume 指定该运行的检查点。Base 使用新模型，仅在 Pilot 审阅确认后运行。

AdamW 按参数维数区分矩阵衰减和向量免衰减；遍历独立 Parameter 保持权重共享。每组微批按真实预测目标数加权，裁剪前记录总梯度范数。学习率按成功更新序号进行线性预热和余弦衰减。评估按目标数加权。人工审阅使用 training_report.md、hyperparameters.md、generation_comparison.md 与 figures/ 下六幅图。日志、生成原始记录和异常记录保存在 logs/。报告按已验证训练步重建，恢复后同一阶段只保留一次。训练时使用已有系统 gnuplot 绘图。

检查点保存随机状态、epoch 起始采样器状态及已消费微批数。恢复后重放相同的采样顺序，跳至下一个微批。Pilot 第 100 步实际重建模型和优化器并比较恢复前后的下一批数据。测试命令为 python -m unittest -v training.tests.test_training。
