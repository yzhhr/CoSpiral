# 权重

[English](README.md) | 中文

| 文件 | 内容 |
|---|---|
| `cospiral-2-4p.safetensors` | 96 个张量，19,131,223 个参数，77 MB。用 Git LFS 存放；如果看到的是一个很小的文本文件，请运行 `git lfs pull` |
| `cospiral-2-4p.json` | 网络、分词和输入设置，以及权重要求的各项哈希 |

SHA-256：`e27a35dc2af188f2cd6860bc3718d2a6d80b897695292002c8c7f5a6ffceccaa`

文件里只有第 67,219 次更新的网络：没有优化器状态，没有路径，也没有卡牌数据。设置里会引用 `configs/removal-ratings.json`。权重与代码使用同一许可。
