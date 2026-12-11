# LMDET × New API

对一个目标模型跨多个 New API 渠道执行 Detect 严格检测，保存可追溯指标，并默认只生成优先级、权重和模型别名建议。自动应用必须显式开启，并在能力预检通过后执行。

当前配置针对 `gpt-6.1-sol` 和渠道 `1,3,18,30`，默认模式为 `dry_run`。参考模型 ID、各渠道 `provider_name` 以及管理写权限尚未在真实实例上确认，因此当前配置不会执行自动修改。

## 安装

需要 Python 3.11+、Node.js 和 `npx`。Detect 包版本固定在配置的 `detector.package` 中。

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
```

首次配置时可从仓库模板创建本地 `.env`；已有 `.env` 时保留原文件并补齐所需变量：

```sh
if [ ! -f .env ]; then cp .env.example .env; fi
```

在 `.env` 中设置：

```dotenv
BASE_URL=https://new-api.example
NEW_API_MODEL_API_KEY=...
NEW_API_ADMIN_TOKEN=...
```

`.env` 只按 dotenv 数据读取，不会作为 shell 执行。模型 Key 与管理令牌分开使用：模型 Key 追加 `-<channel_id>` 后只发送到固定渠道；管理令牌只用于已实现的渠道读取和获授权后的渠道编辑。

`BASE_URL` 可填写 New API 实例根地址（例如 `https://new-api.example`），也可填写带 `/v1` 的 API 地址。检测代理会规范化两种形式，并只向上游发送一次 `/v1` 路径。

调用 Detect 的子进程还需要收到 `API_KEY`、`BASE_URL` 和 `MODEL`：其中 `API_KEY` 是追加当前渠道后缀的模型 Key，`BASE_URL` 是上面的实例地址，`MODEL` 是该渠道实际请求的公开模型名。`NEW_API_ADMIN_TOKEN`（程序内的 `admin_access_token`）只供父进程调用 New API 管理接口使用，不应传给 Detect。

## 配置确认

只读预检不会写入 New API：

```sh
lmdetect preflight --json
```

完成真实实例核对后，才在配置中填写 `reference_model_id` 和渠道 `provider_name`。`confirmed_capabilities` 只用于记录已经人工验证过的能力，支持以下值：

- `management_write`：管理令牌具备渠道编辑权限。
- `management_scope`：已确认管理令牌只开放渠道读取与必要的渠道编辑范围。
- `channel_field_updates`：已在当前实例版本验证只提交指定渠道字段时会正确保留其它设置。
- `fixed_channel_permission`：模型 Key 所属管理员用户可使用固定渠道。
- `model_call_permission`：目标模型与渠道调用权限已确认。
- `alias_routing`：别名已经通过固定渠道验证可路由到目标上游。
- `alias_visibility`：别名可由固定渠道模型列表返回，并可被检测 Key 使用。
- `alias_billing`：别名模型可见性和计费规则已确认。

未确认的写权限、固定渠道、模型调用权限、别名路由、别名可见性或计费能力会阻止应用模式。`reference_model_id` 为空时，即使 Detect 返回候选概率，也不会生成目标置信度；缺少 `provider_name` 或别名能力确认时不会写入别名隔离。

## 运行

试运行仍会执行模型检测，但只写本工具自己的报告、日志和历史：

```sh
lmdetect run --dry-run --json
```

确认配置和权限后显式应用：

```sh
lmdetect run --apply --json
```

每次运行生成：

- `reports/<run-id>.json`：独立机器可读报告。
- `reports/raw/<run-id>/`：Detect 原始报告和复用挑战。
- `logs/<run-id>.jsonl`：脱敏运行日志。
- `data/lmdetect.sqlite3`：检测历史与渠道变更审计。

三个连续有效结果低于 `88` 后建议隔离，三个连续结果达到 `95` 后建议恢复。观察、失败或不可判定结果会打断连续计数。同一置信度层内，分别对首字耗时和首字后完成耗时计算并列平均名次，再按 `(n-1-rank)/(n-1)×100` 映射到 `0–100`，两项等权平均并取整。单渠道或耗时完全并列时保留原权重。

## 重放与回滚

重放保存的报告，不发送模型请求，不读取或修改 New API：

```sh
lmdetect replay reports/<run-id>.json --json
```

按变更 ID 回滚：

```sh
lmdetect rollback change-... --json
```

回滚只恢复本工具记录的字段。当前值与工具写入值不一致时返回 `conflict`，不会覆盖外部修改。

## 每日定时

仓库中的 [`deploy/lmdetect.service`](deploy/lmdetect.service) 与 [`deploy/lmdetect.timer`](deploy/lmdetect.timer) 是系统级部署模板。复制前按实际安装目录、用户和 Python 路径修改。timer 每天运行一次，带最多 15 分钟随机延迟；服务通过 `data/lmdetect.lock` 防止重叠运行。

模板默认执行试运行。确认全部能力并准备真实写入后，才把服务的 `ExecStart` 改为 `lmdetect ... run --apply`。假定项目安装到 `/opt/lmdetect`、运行用户为 `lmdetect`，先创建状态与 npm 缓存目录并安装单元：

```sh
sudo install -d -o lmdetect -g lmdetect -m 0700 \
  /opt/lmdetect/cache/npm \
  /opt/lmdetect/data \
  /opt/lmdetect/logs \
  /opt/lmdetect/reports
sudo chown lmdetect:lmdetect /opt/lmdetect/.env
sudo chmod 600 /opt/lmdetect/.env
sudo install -m 0644 deploy/lmdetect.service deploy/lmdetect.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now lmdetect.timer
sudo systemctl list-timers lmdetect.timer
sudo journalctl -u lmdetect.service
```

服务将 `NPM_CONFIG_CACHE` 指向 `/opt/lmdetect/cache/npm`，因此在 `ProtectHome=true` 下仍能缓存固定版本 Detect 包。若沿用其他安装目录或用户，需要同步修改单元中的 `User`、`Group`、`WorkingDirectory`、`ExecStart`、`Environment` 和 `ReadWritePaths`。

## 验证

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
python3 -m compileall -q src tests
```

SSE 集成测试会在 `127.0.0.1` 启动临时模拟服务。受限沙箱若禁止绑定本地端口，需要在允许本地网络的环境中运行该测试。
