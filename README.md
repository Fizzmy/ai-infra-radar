# AI Infra Radar — 每日 arXiv / GitHub 情报雷达 & 按需全文精读

面向 **AI Infra（大模型预训练与后训练优化）** 研究者与工程师的个人每日情报系统。

**零第三方 Python 依赖**（纯 Python 3.9+ 标准库即可运行），支持 **Windows / macOS / Linux / GitHub Actions**，每天自动扫描**近 3 周（21 天，可配）**的 **arXiv + HuggingFace Daily Papers + GitHub** 候选池，经「90 天历史去重（推过不再推）→ 规则画像初筛与轻时效加权 → LLM 批量语义打分」只精选最硬核的 **Top 5 论文 + Top 3 开源项目**推送到**企业微信 / 飞书群机器人**；看到感兴趣的编号后，随时一条命令或给 AI Agent 发一句 `精读 #2` 即可拉取 **arXiv 官方 HTML / LaTeX 源码全文**（公式与实验表格完整保留）或浅克隆 GitHub 仓库进行深度拆解。

---

## 核心特性

- **零外部依赖，开箱即用**：核心采集、去重、LLM 重排、企微/飞书推送、arXiv HTML/LaTeX 解析全部基于 Python 3.9+ 标准库（仅兜底无源码的老 PDF 论文时可选装 `pymupdf`）。
- **近 3 周滚动候选池 + 四层去重，不断档也不刷屏**：
  1. **近 21 天滚动采集**（可在 `profile.json` 自定义 `lookback_days`，支持 arXiv 自动分页）：周末/节假日也有高分未读论文可推，前几天撞车排在 #6～#10 的硬核论文会在后续顺延补捞，不会石沉大海；
  2. **90 天历史推送去重**（`data/seen.json`）：论文按规范化 arXiv ID（去版本号 `v1/v2`）去重，仓库按 `owner/repo` 去重，重点关注仓库官方发布按 `owner/repo@tag` 去重（同版本不重推，发新版本自动推），保留期自动保证不少于抓取窗口的 2 倍；
  3. **同日跨源去重 & 防重发标记**（`data/sent-YYYY-MM-DD`）：自动合并 arXiv 与 HuggingFace Daily Papers 的同一篇论文，且当天重复触发自动跳过（需强发加 `--force`）；
  4. **跨平台并发文件锁**（`data/radar.lock`）：Unix `fcntl` + Windows `msvcrt`，避免重叠执行。
- **两阶段漏斗精选 + 垃圾仓库过滤**：
  - 规则画像（[profile.json](profile.json)）内置预训练/后训练高频关键词、核心机构加权、非目标领域屏蔽及 SEO 垃圾仓库过滤；
  - 可选接任意 **OpenAI 兼容大模型**（自动兼容 `/chat/completions` 与 `/responses`）做批量语义排序与 1 句话中文硬核点评，未配置或调用失败时自动优雅降级为规则排序。
- **双推送通道 + 本地导出**：同时支持**企业微信群机器人**（纯文本可一键转发微信，自动按字节分段，也可切换 Markdown）与**飞书自定义群机器人**，也支持 `--export-only` 仅导出文本/JSON 供外部流程消费。
- **高保真全文抓取（为精读而生）**：[fetch_paper.py](fetch_paper.py) 按 `arXiv 官方 HTML5 (LaTeXML) → LaTeX e-print 源码 → PDF` 优先级抓取，完整保留 `<math>` LaTeX 公式和 Markdown 实验表，自动截断参考文献节省上下文 Token。

---

## 系统架构

```mermaid
flowchart LR
    A["arXiv API"] --> D["聚合与同日去重"]
    B["HuggingFace Daily Papers"] --> D
    C["GitHub Releases & Search"] --> D
    D --> E["规则画像初筛 + 90天 seen.json 去重"]
    E --> F["LLM 批量打分与中文点评（可选）"]
    F --> G["企业微信 / 飞书群机器人"]
    F --> H["data/latest.json（每日编号索引 #1~#8）"]
    H --> I["fetch_paper.py（arXiv HTML/LaTeX 或 GitHub 浅克隆）"]
    I --> J["AI Agent 按 AGENTS.md 精读并归档 notes/"]
```

---

## 推送效果预览

```text
📡 AI Infra 每日雷达 2026.12.01（初筛 204 → 精选 6）
今日看点：聚焦异步 RLVR 权重同步与 FP8 MoE 通信掩盖优化。

【论文精选｜预训练 & 后训练优化】
#1 [9.4分 · 后训练RL · 有代码 · HF▲38] PocketRL: Asynchronous Off-Policy GRPO with Zero-Copy Weight Sync
  • 通过训推分离与异步零拷贝权重同步消除 rollout 长尾气泡，64卡吞吐提升 1.8x。
  • 论文：https://arxiv.org/abs/2511.xxxxx | 代码：https://github.com/example/pocketrl
...

【开源动态｜核心版本 & 新项目】
#6 [新版本 · RL框架] volcengine/verl v0.x.y
  • 新增 SGLang 异步 rollout 与 FP8 训练支持，降低大规模 RLVR 显存占用。
  • 链接：https://github.com/volcengine/verl/releases/tag/v0.x.y

💡 按需精读：直接运行 `python fetch_paper.py #1` 或给 AI Agent 发「精读 #1」「对比 #1 #2」「扒源码 #6」即可深读全文并归档笔记。
```

---

## 1. 快速开始（3 分钟体验）

需要 **Python 3.9+**，无需 `pip install`：

```bash
# 1. 克隆仓库
git clone https://github.com/Fizzmy/ai-infra-radar.git
cd ai-infra-radar

# 2. 免配置直接试跑一次（仅规则初筛 + 终端预览，不发任何消息、不写已读记录）
python3 radar.py --dry-run --no-llm
```

### 配置推送与 LLM 重排

```bash
cp config.example.json config.json
```

编辑 `config.json`（已被 `.gitignore` 忽略，**切勿提交到仓库**）：

```json
{
  "wecom": {
    "webhook_url": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=YOUR_WECOM_KEY",
    "text_format": "wechat"
  },
  "feishu": {
    "webhook_url": ""
  },
  "llm": {
    "enabled": true,
    "api_base": "https://api.openai.com/v1",
    "api_key": "YOUR_LLM_API_KEY",
    "model": "gpt-4o-mini",
    "api_style": "auto",
    "temperature": 0.2,
    "timeout_seconds": 60
  },
  "github": {
    "token": ""
  }
}
```

#### 配置项说明

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `wecom.webhook_url` | 二选一 | 企业微信群机器人 Webhook 地址（留空则不推企微） |
| `wecom.text_format` | 否 | `wechat`（默认，纯文本可直接转发微信，自动按 1950 字节分段）或 `markdown` |
| `feishu.webhook_url` | 二选一 | 飞书自定义群机器人 Webhook 地址（可与企微同时开启） |
| `llm.enabled` | 否 | `true` 启用大模型语义重排与中文点评；`false` 则纯规则打分 |
| `llm.api_base` / `api_key` / `model` | 启用 LLM 时必填 | 支持任意 OpenAI 兼容接口（OpenAI / DeepSeek / 通义 / OpenRouter / 自建网关等） |
| `llm.api_style` | 否 | `auto`（默认，自动尝试 `/chat/completions` 与 `/responses`）、`chat` 或 `responses` |
| `github.token` | 强烈建议 | 免费只读 GitHub Personal Access Token，避免匿名 60 次/小时限流导致漏抓开源动态 |

> **支持环境变量覆盖**（适合 Docker / GitHub Actions / 服务器免落盘密钥）：
> `WECOM_WEBHOOK_URL`、`FEISHU_WEBHOOK_URL`、`LLM_API_BASE`、`LLM_API_KEY`、`LLM_MODEL`、`GITHUB_TOKEN`。

### 测试推送与正式运行

```bash
# 测试已配置的企微 / 飞书机器人连通性
python3 radar.py --test-webhook

# 启用 LLM 在终端完整预演（不推消息、不记入 seen.json）
python3 radar.py --dry-run

# 正式推送今日雷达（写入 data/latest.json 与 data/seen.json）
python3 radar.py
```

---

## 2. 按需拉取全文 & AI Agent 点菜精读

雷达运行后会生成 `data/latest.json`，为当天精选的论文和项目分配 `#1`～`#8` 编号：

```bash
# 查看今日榜单编号
python3 fetch_paper.py --list

# 拉取 #1 论文全文（优先 arXiv HTML5 -> LaTeX 源码 -> PDF）
python3 fetch_paper.py #1

# 直接按 arXiv ID / 链接拉取任意论文
python3 fetch_paper.py 2511.12345

# 拉取 GitHub 项目 README、文件树并自动浅克隆源码到 data/repos/
python3 fetch_paper.py #6
python3 fetch_paper.py volcengine/verl --no-clone   # 仅拉 README 与目录树，不克隆
```

脚本会在 stdout 输出结构化 JSON 清单（含 `content_path`、`cloned_path`、`suggested_note_path`）。

### 搭配 Open Cowork / Claude Code / Codex 精读
仓库内置了 [AGENTS.md](AGENTS.md) 精读规范（6 大 AI Infra 工程师视角板块：系统瓶颈 → 核心方法与公式 → 量化实验数据 → 消融与复现坑 → 开源评估 → 实战启发）。只需将本仓库目录设为 Agent 工作区（或在对话里引用 `AGENTS.md`），即可直接用自然语言点菜：
- `精读 #2`
- `对比今天雷达里的 #1 和 #3`
- `扒一下 #6 的源码架构`
- `精读 https://arxiv.org/abs/2511.xxxxx`

Agent 会先调 `fetch_paper.py` 拿完整正文（绝不靠摘要编造数据），把精简摘要回复到聊天窗口，并将完整 Markdown 笔记自动归档到 `notes/YYYY-MM/`。

---

## 3. 自定义你的研究方向画像

默认 [profile.json](profile.json) 面向 **AI Infra（大模型预训练 & 后训练优化）**，你可以按自己的方向任意调整，无需改一行 Python 代码：

- `research_focus`：给大模型排序用的自然语言研究定位；
- `arxiv.queries`：arXiv 检索表达式与分类（默认 `cs.DC / cs.LG / cs.CL / cs.AR / cs.PF / cs.AI`）；
- `github.watched_repos`：重点追踪官方 Release 的核心仓库列表（默认含 `verl`、`sglang`、`vllm`、`Megatron-LM`、`TransformerEngine`、`torchtitan`、`tilelang`、`flashinfer`）；
- `scoring.high_priority_keywords` / `medium_priority_keywords` / `watched_orgs_or_authors` / `exclude_keywords`：控制规则初筛权重与屏蔽词；
- `output.top_papers` / `top_repos`：每日推送条数（默认 5 篇论文 + 3 个开源项目）。

---

## 4. 自动化定时部署指南

### 方案 A：Windows 计划任务（推荐给 24h 云电脑）

在 PowerShell 执行仓库自带的一键注册脚本（使用 `pythonw.exe` 后台静默运行，不弹黑框）：

```powershell
# 注册每天 09:15 自动执行并立即试跑一次
powershell -ExecutionPolicy Bypass -File C:\path\to\ai-infra-radar\scripts\setup_windows_task.ps1 -RunNow

# 常用管理参数：
#   -RunTime "08:30"   自定义每日推送时间
#   -Status            查看计划任务状态与上次执行结果
#   -Remove            卸载计划任务
```

### 方案 B：Linux / macOS `crontab`

```cron
# 每天北京时间 09:15 自动执行并记录日志
15 9 * * * cd /path/to/ai-infra-radar && /usr/bin/python3 radar.py >> radar.log 2>&1
```

### 方案 C：GitHub Actions（零服务器免费托管）

Fork 本仓库后，在仓库 **Settings → Secrets and variables → Actions** 中配置：
- `WECOM_WEBHOOK_URL` 或 `FEISHU_WEBHOOK_URL`
- `LLM_API_BASE`、`LLM_API_KEY`、`LLM_MODEL`（可选）
- `GITHUB_TOKEN`（GitHub Actions 自动提供，可直接使用 `${{ secrets.GITHUB_TOKEN }}`）

新建定时 workflow 每日 `01:15 UTC`（北京时间 `09:15`）运行 `python radar.py` 即可（如需跨天持久化 `data/seen.json`，配合 `actions/cache` 缓存 `data/` 目录）。

---

## 5. 常用命令行参数一览

```bash
# radar.py
python3 radar.py --dry-run                       # 预演（不推送、不写 seen.json）
python3 radar.py --dry-run --no-llm              # 无 LLM 纯规则快速预演
python3 radar.py --force                         # 忽略今日已发标记强制重推
python3 radar.py --ignore-seen --dry-run         # 忽略 90 天历史去重（调试用）
python3 radar.py --date 2026-12-01 --dry-run     # 指定日期运行
python3 radar.py --export-dir ./out --export-only # 仅导出 radar.txt 和 latest.json，不推 Webhook
python3 radar.py --test-webhook                  # 测试企微/飞书 Webhook

# fetch_paper.py
python3 fetch_paper.py --list                    # 列出今日榜单编号
python3 fetch_paper.py #1                        # 拉取今日 #1 完整正文
python3 fetch_paper.py 2511.12345 --max-chars 80000
python3 fetch_paper.py owner/repo --no-clone
```

---

## 6. 项目结构与本地开发测试

```text
ai-infra-radar/
├── radar.py                     # 每日采集、规则初筛、90天去重、LLM 重排与推送入口
├── fetch_paper.py               # 论文全文（HTML/LaTeX/PDF）与 GitHub 仓库抓取器
├── common.py                    # 跨平台锁、HTTP、LLM、企微/飞书推送等公共模块
├── profile.json                 # 研究兴趣画像与检索/打分配置
├── config.example.json          # 密钥与推送配置模板（复制为 config.json 使用）
├── AGENTS.md                    # 供 AI Agent 遵循的 AI Infra 深度精读规范
├── scripts/
│   └── setup_windows_task.ps1   # Windows 计划任务一键注册/查看/卸载脚本
├── tests/
│   └── test_radar.py            # 离线单元测试
└── .github/workflows/ci.yml     # 跨平台（Linux/macOS/Windows）自动测试 CI
```

运行全部离线单元测试：

```bash
python3 -m unittest discover -s tests -v
```

---

## 7. 常见问题（FAQ）

- **Windows 云电脑报 `CERTIFICATE_VERIFY_FAILED`（HTTPS 证书校验失败）怎么办？**
  1. 先安装 Mozilla 最新根证书包：`pip install certifi`（本脚本会自动叠加加载 `certifi` 与系统根证书库，同时保持严格 TLS 校验）；
  2. 如果使用了带 HTTPS 解密的企业/本地代理，将代理的根证书路径配置到环境变量 `SSL_CERT_FILE`；
  3. 核对系统时钟是否正确（时间偏差过大会导致合法证书被判为过期/尚未生效）。
- **GitHub 开源动态经常为空？**
  匿名调用 GitHub Search / Releases API 每小时限流 60 次（云主机共享出口 IP 很容易撞限流）。在 `config.json` 的 `github.token`（或环境变量 `GITHUB_TOKEN`）中填入一个免费的只读 GitHub PAT 即可提升至 5000 次/小时。
- **周末或节假日推送提示「今日暂无高匹配新论文」？**
  arXiv 在美东时间周五晚至周日停更，属于正常现象，恢复更新后会自动拉取。
- **极少数老论文没有 HTML / LaTeX 源码怎么办？**
  `fetch_paper.py` 会自动回退下载 PDF；如希望脚本直接抽取 PDF 纯文本，可选安装 `pip install pymupdf`。

---

## License

[MIT](LICENSE)
