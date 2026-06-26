# Plugin Quant Visual MatMul All Blocks Route V1

这个目录是一条新的独立实验链，目标是把 `qwen3vl` visual 的全部 `24` 个 blocks 一次性导出成一个 ONNX。

这条路线的范围只覆盖 visual blocks：

- 输入仍然复用 block0 入口的三路张量
  - `hidden_states_in`
  - `rotary_pos_emb`
  - `attention_mask`
- 输出固定为 `4` 路
  - `hidden_states`
  - `deepstack_hidden_0`
  - `deepstack_hidden_1`
  - `deepstack_hidden_2`

其中 deepstack 对应的全局 block 索引是：

- `5`
- `11`
- `17`

## 当前状态

这条全量 blocks 路线已经实现并实际跑过一轮指定配置：

- `quant_strategy=Quant_aigc_ptq`
- `weight.bit=8`
- `weight.group_size=128`
- `weight.weight_algo=min_max`
- `input.bit=8`
- `input.input_algo=min_max`
- `input.unsigned_quant=true`
- `num_samples=2`
- `platform=kirinx90`

当前实测结果是：

- `prepare / calibrate / export-onnx` 成功
- `dopt_config.all_blocks.json`、`fake_quant_weight.pth`、`quant_params_file`、ONNX 都已经生成
- OMC 失败，未生成 `.omc`

对应产物目录：

- `model_visual_plugin_matmul_all_blocks_w8a8`

关键文件：

- 配置摘要：
  - `model_visual_plugin_matmul_all_blocks_w8a8/config_summary.json`
- ONNX 导出报告：
  - `model_visual_plugin_matmul_all_blocks_w8a8/onnx/export_report.json`
- OMC 日志：
  - `model_visual_plugin_matmul_all_blocks_w8a8/omc_output/omc_kirinx90.log`

## 当前失败结论

这次失败不是节点名映射问题，也不是 `fake_quant_weight` 对不上：

- `export_report.json` 中：
  - `missing_keys = []`
  - `unexpected_keys = []`
- 输出节点已经正确导成：
  - `hidden_states`
  - `deepstack_hidden_0`
  - `deepstack_hidden_1`
  - `deepstack_hidden_2`

当前卡点主要有两层：

- 全图中 attention 相关 `Mul` 太多，NPUCL 分区数量超过阈值
  - 日志里有：
    - `Partition of type: NPUCL is more than 9, will rollback to CPU`
- 回退到 CPUCL 后，又在 `q_proj` 的 `MatMul` 上失败
  - 日志尾部报：
    - `Node:blocks.0.self_attn.q_proj Verify inputs data type:4 and filter data type:0 fail, not support currently.`

也就是说，这条全量 blocks 路线当前不是“量化参数没生效”，而是：

- 全量图规模下，attention 中的 `Mul` / 分区行为先让编译器回退
- 回退后 CPUCL 不接受当前 `UINT8 x FP32` 这类 `MatMul` 组合

## ONNX 现状

这次导出的全量 blocks ONNX 统计为：

- `Gemm = 0`
- `MatMul = 192`
- `BatchMatMul = 0`
- `Mul = 312`
- `Add = 408`

可以看到，相比单个 chunk，这张图大很多，attention 附近的 `Mul` 也显著增多。

## 主要文件

- `visual_plugin_quant_matmul_all_blocks_route.py`
  - 单文件完成 `prepare / calibrate / export-onnx / all`
- `run_visual_plugin_matmul_all_blocks_omc.sh`
  - 使用本目录生成的 `quant_params_file` 和 ONNX 跑 OMC

## 环境准备

```bash
source /data/dahu/anaconda3/etc/profile.d/conda.sh
conda activate llama
export DDK_DOPT=/data/fengdahu/cann_codesampe/DDK-tools-next-6.0.1.0/tools/tools_dopt/dopt_pytorch_py3
export PYTHONPATH=$DDK_DOPT:/data/dahu/mlsys/MNN/transformers/llm/export:$PYTHONPATH

cd /data/dahu/mlsys/MNN/transformers/llm/export/plugin_quant_visual_matmul_all_blocks_route_v1
```

## 输入说明

这条路线默认直接复用旧校准目录里的 `chunk_00` 输入样本：

- 默认 `input_dir`：
  - `/data/dahu/mlsys/MNN/transformers/llm/export/pytorch_visual_omc6_route_v1/model_visual_omc6_calib/calib_inputs`
- 默认 `sample_prefix`：
  - `chunk_00`

这是因为“全量 blocks 一次导出”的输入，仍然就是 block0 的入口张量。

如果你之后换新的样本目录，也可以显式传：

- `--input_dir`
- `--sample_prefix`

## 可选: 本地生成任意 SeqLen 校准输入

这个目录现在也带了一份本地副本脚本：

- `collect_visual_act_stats_v6.py`

它可以直接生成目标 `seq_len` 对应的新 `calib_inputs`，这样比沿用旧 `256` 样本更稳妥。

例如生成 `seq_len=512` 的新输入：

```bash
python collect_visual_act_stats_v6.py \
  --path /data/fengdahu/model/mobi0429_2B__nore_halfimage \
  --dst_path ./model_visual_plugin_matmul_all_blocks_calib_seq512 \
  --npu_chunks 6 \
  --visual_gptq_path /data/fengdahu/model/mobi0429_2B_halfimage-quant-gptq-w4a16-n128-s1024-visual/mobi0429_2B__nore_halfimage-w4g128 \
  --num_samples 4 \
  --seq_len 512 \
  --dtype fp16
```

生成后的输入目录是：

- `./model_visual_plugin_matmul_all_blocks_calib_seq512/calib_inputs`

如果你想把这套 `seq_len=512` 输入接到全量 blocks 后续链路，可以这样：

```bash
python visual_plugin_quant_matmul_all_blocks_route.py \
  --route_dir ./model_visual_plugin_matmul_all_blocks_seq512 \
  --input_dir ./model_visual_plugin_matmul_all_blocks_calib_seq512/calib_inputs \
  --sample_prefix chunk_00 \
  --num_samples 2 \
  --force_regen \
  all
```

## 可选 Rotary 补丁

默认不加 `--use_qwen3_style_rotary`，保持当前全量 blocks 路线原始的 rotary 导出逻辑。

只有显式传入该参数时，脚本才会在导出阶段把 rotary 的内部实现切到更接近官方 `Qwen3` 的形式：

- 外部输入 `rotary_pos_emb` 的打包格式保持不变
- 不修改 `utils` 目录
- 只修改 export adapter 内部对 `rotary_pos_emb` 的消费方式
- 把 `q/k` 的 rotary 应用改成更接近官方的 `[B, H, S, D]` + `[B, 1, S, D]` 广播布局

这个开关默认关闭，因此不会影响现有全量路线的默认行为。

## 一条命令跑到 ONNX

下面这条就是当前实测使用的命令：

```bash
python visual_plugin_quant_matmul_all_blocks_route.py \
  --route_dir ./model_visual_plugin_matmul_all_blocks_w8a8 \
  --quant_strategy Quant_aigc_ptq \
  --weight_bit 8 \
  --weight_algo min_max \
  --act_bit 8 \
  --input_algo min_max \
  --input_unsigned_quant \
  --num_samples 2 \
  --group_size 128 \
  --force_regen \
  all
```

如果你想在**不改变外部 `rotary_pos_emb` 输入格式**的前提下，测试更接近官方 `Qwen3` 的 rotary 导出方式，可以这样：

```bash
python visual_plugin_quant_matmul_all_blocks_route.py \
  --route_dir ./model_visual_plugin_matmul_all_blocks_qwen3rotary \
  --quant_strategy Quant_aigc_ptq \
  --weight_bit 8 \
  --weight_algo min_max \
  --act_bit 8 \
  --input_algo min_max \
  --input_unsigned_quant \
  --num_samples 2 \
  --group_size 128 \
  --force_regen \
  --use_qwen3_style_rotary \
  all
```

如果你前面的量化产物已经准备好了，只想重导 ONNX 做对比，也可以直接：

```bash
python visual_plugin_quant_matmul_all_blocks_route.py \
  --route_dir ./model_visual_plugin_matmul_all_blocks_qwen3rotary \
  --use_qwen3_style_rotary \
  export-onnx
```

这条命令成功后会生成：

- `dopt_config.all_blocks.json`
- `quant_output/calibrated_all_blocks.pth`
- `quant_output/fake_quant_weight.pth`
- `quant_output/quant_params_file`
- `onnx/visual_all_blocks.onnx`
- `route_config.json`

## 跑 OMC

```bash
PLATFORM=kirinx90 \
bash run_visual_plugin_matmul_all_blocks_omc.sh \
  ./model_visual_plugin_matmul_all_blocks_w8a8 \
  fp16
```

当前这一步会失败，日志末尾是：

- `OMG generate offline model failed`

## 现阶段如何判断结果

如果你想快速判断这条全量路线当前是不是成功，直接看三件事：

- `onnx/export_report.json` 是否为：
  - `missing_keys = []`
  - `unexpected_keys = []`
- `omc_output` 下是否真正生成：
  - `visual_plugin_matmul_all_blocks_quantized.omc`
- `omc_kirinx90.log` 末尾是：
  - `SaveCompiledModelToFile SUCCESS`
  - `OMG generate offline model success`

当前这次实测只有前两步里的 ONNX 阶段成功，OMC 还没有成功。

```bash
python visual_plugin_quant_matmul_route.py \
  --route_dir ./model_visual_plugin_matmul_chunk0 \
  --chunk_index 0 \
  --npu_chunks 6 \
  --num_samples 2 \
  all
```

如果你想直接用自定义的 `weight_bit / group_size / act_bit` 跑完整链路，可用：

```bash
python visual_plugin_quant_matmul_route.py \
  --route_dir ./model_visual_plugin_matmul_chunk0_g64 \
  --chunk_index 0 \
  --npu_chunks 6 \
  --num_samples 2 \
  --force_regen \
  --weight_bit 4 \
  --group_size 64 \
  --act_bit 16 \
  all
```

同理，你也可以在 `all` 模式下同时传入：

- `--quant_strategy`
- `--weight_algo`
- `--input_algo`
- `--input_unsigned_quant`

例如一条命令直接跑到 ONNX，并生成 `A8 + unsigned + algo` 风格的 `dopt_config`：

```bash
python visual_plugin_quant_matmul_route.py \
  --route_dir ./model_visual_plugin_matmul_chunk0_a8 \
  --chunk_index 0 \
  --npu_chunks 6 \
  --quant_strategy Quant_aigc_ptq \
  --weight_bit 4 \
  --group_size 128 \
  --weight_algo group_min_max \
  --act_bit 8 \
  --input_algo min_max \
  --input_unsigned_quant \
  --num_samples 2 \
  --force_regen \
  all
```

如果你想保留 `weight.bit=4` 但完全不生成 `weight.group_size`，可以这样写：

```bash
python visual_plugin_quant_matmul_route.py \
  --route_dir ./model_visual_plugin_matmul_chunk0_no_group \
  --chunk_index 0 \
  --npu_chunks 6 \
  --weight_bit 4 \
  --omit_group_size \
  --act_bit 16 \
  --num_samples 2 \
  --force_regen \
  all
```

如果你要直接走 `kirin9020` 的可选 output-quant 配置，可用：

```bash
python visual_plugin_quant_matmul_route.py \
  --route_dir ./model_visual_plugin_matmul_chunk0_kirin9020 \
  --chunk_index 0 \
  --npu_chunks 6 \
  --num_samples 2 \
  --force_regen \
  --enable_output_quant \
  all
```

如果你既想尝试 `kirin9020`，又想自定义 `weight_bit / group_size / act_bit`，也可以组合使用：

```bash
python visual_plugin_quant_matmul_route.py \
  --route_dir ./model_visual_plugin_matmul_chunk0_kirin9020_g64 \
  --chunk_index 0 \
  --npu_chunks 6 \
  --num_samples 2 \
  --force_regen \
  --weight_bit 4 \
  --group_size 64 \
  --act_bit 16 \
  --enable_output_quant \
  all
```

## Kirin9020 说明

- 这是基于官方文档里对 grouplinear 的补充配置做的可选实现，默认关闭
- 只有在传入 `--enable_output_quant` 时，线性层才会追加：
  - `"output": {"bit": 16, "per_channel": true, "input_algo": "min_max"}`
- 不传该参数时，生成的 `dopt_config.chunk_00.json` 继续保持现有默认行为
- 跑 OMC 时，把平台切到 `kirin9020` 即可：

```bash
PLATFORM=kirin9020 \
bash run_visual_plugin_matmul_omc.sh \
  ./model_visual_plugin_matmul_chunk0_kirin9020 \
  fp16
```

## 主要产物

- `dopt_config.chunk_00.json`
- `config_summary.json`
- `quant_output/calibrated_chunk_00.pth`
- `quant_output/fake_quant_weight.pth`
- `quant_output/quant_params_file`
- `onnx/visual_blocks_npu_0.onnx`
- `onnx/export_report.json`
- `route_config.json`
- `omc_output/visual_plugin_matmul_quantized.omc`
- `omc_output/omc_kirinx90.log`
