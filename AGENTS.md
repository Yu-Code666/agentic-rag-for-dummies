# 仓库指南（Repository Guidelines）

## 项目结构与模块组织

- `project/`：模块化 Python 应用
  - `project/app.py`：入口（Gradio UI）
  - `project/config.py`：统一配置（模型、切块、存储路径）
  - `project/core/`：系统初始化 + 文档摄取 + 对话接口
  - `project/rag_agent/`：LangGraph Agent（graph/nodes/edges/tools/prompts/schemas）
  - `project/db/`：Qdrant 与 parent-store 管理器
  - `project/ui/`：Gradio UI 与 CSS
- Notebook：`Agentic_Rag_For_Dummies.ipynb`（教程）、`pdf_to_md.ipynb`（PDF→Markdown 流程）
- 资源：`assets/`（文档用图片/GIF）
- 运行时数据（已被 gitignore）：`docs/`（PDF 输入）、`markdown_docs/`、`qdrant_db/`、`parent_store/`

## 构建、测试与开发命令

- 安装依赖：`python -m venv venv && source venv/bin/activate && pip install -r requirements.txt`
- 本地运行：`python project/app.py`（Gradio 默认 `http://127.0.0.1:7860`）
- Docker：`docker build -f project/Dockerfile -t agentic-rag .` 然后 `docker run -p 7860:7860 agentic-rag`
- 快速语法检查：`python -m compileall project`

## 代码风格与命名约定

- Python：4 空格缩进；函数尽量小、单一职责。
- 命名：`snake_case`（函数/变量）、`PascalCase`（类）、`ALL_CAPS`（`project/config.py` 中的常量）。
- 关注点分离：UI 放在 `project/ui/`；检索工具放在 `project/rag_agent/tools.py`；图编排放在 `project/rag_agent/graph.py`。
- 当前未配置格式化/静态检查工具；请保持改动聚焦，风格与周边代码一致。

## 测试指南

- 当前没有自动化测试套件。提 PR 前请运行 `python -m compileall project`，并用 `python project/app.py` 做一次冒烟运行。
- 若新增测试，建议使用 `pytest`，文件命名 `tests/test_*.py`。

## Commit 与 Pull Request 指南

- 提交历史常见 Conventional Commits（`feat:`/`fix:`/`docs:`/`refactor:`），也有简短祈使句。新提交建议优先使用 Conventional Commits。
- PR 建议包含：清晰描述 + 修改动机、复现/验证步骤（使用的 provider/model）、以及 UI 改动的截图/GIF。
- 不要提交敏感信息（API key 等）或运行时生成目录（`qdrant_db/`、`markdown_docs/`、`parent_store/`）。

## 配置与安全提示

- 通过环境变量配置 LLM Provider（如 `OPENAI_API_KEY`、`GOOGLE_API_KEY`、`ANTHROPIC_API_KEY`），并确保不进入 git。
- 运行时参数（模型/切块/路径）统一在 `project/config.py` 中调整；如影响行为，请同步更新 `README.md`。
