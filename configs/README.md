# MCP 外部 server 示例配置

`mcp.example.json` 是三个只读外部 MCP server 的示例配置（2026-11-07 实测）；**核心不依赖它们**，通过 `uvx`/`npx` 按需启动。

## 实测（2026-11-07）

| server | 启动方式 | tools/list | 只读边界 |
|---|---|---|---|
| git | `uvx mcp-server-git --repository .` | 14 工具 | `git_status/log/diff/show` 只读；`commit/add/reset` 不接 |
| markitdown | `uvx markitdown-mcp` | 1 工具 | `convert_to_markdown` 只读 |
| playwright | `cmd /c npx -y @playwright/mcp@latest --headless` | 25 工具 | 只读 snapshot/console/network；禁止 unsafe code/表单提交 |

uv/npm 缓存必须指到可写目录：`.tmp/uv_cache`、`.tmp/uv_tools`、`.tmp/uv_bin`、`.tmp/uv_temp`、`.tmp/npm_cache`。否则 Windows 低完整性进程会在 `%LOCALAPPDATA%/uv` 或 `D:\nodejs\node_cache` 报 `EPERM/拒绝访问`。

## 不接

Serena（GPL-3.0，且有编辑/重构工具）、browser-use MCP（agent 框架，不是可控工具层）、GitHub MCP（本地仓库不需要，PAT 是额外风险）、Exa/Tavily/Firecrawl（SaaS、出网、计费）。

`evo-mcp` 自带 6 个只读 + 2 个 F 写工具，不需要这个示例配置。
