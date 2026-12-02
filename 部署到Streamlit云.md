# 部署到 Streamlit Community Cloud（得到 xxx.streamlit.app 链接）

目标：把项目部署成 `https://你的名字-糖尿病预测.streamlit.app/` 这样的公开链接，
不带任何工具平台字样，和例子里的 `hotel-sentiment-app-xxx.streamlit.app` 是同一种。

全程免费，需要：一个 GitHub 账号 + 一个浏览器。约 10 分钟。

---

## 第 1 步：准备 GitHub 仓库

1. 打开 https://github.com ，注册 / 登录。
2. 点右上角 `+` → `New repository`。
3. 填写：
   - Repository name：`diabetes-prediction`（随便起，英文）
   - 选 **Public**（公开，免费部署的前提）
   - 勾选 `Add a README file`
   - 其他默认，点 `Create repository`。

## 第 2 步：把项目文件传上去

进入新仓库页面，点 `Add file` → `Upload files`，
把 `diabetes-project` 文件夹里的**全部内容**选中上传（包括 `src`、`data`、
`models`、`images`、`output` 五个文件夹，`requirements.txt`，`README.md`）。

> 注意：是上传文件夹里的**内容**，不是把 `diabetes-project` 这个文件夹本身传上去。
> 传完后仓库根目录应该能看到 `requirements.txt`、`src` 等。

拉到页面底部，提交信息填 `initial commit`，点 `Commit changes`。

## 第 3 步：在 Streamlit Cloud 部署

1. 打开 https://share.streamlit.io/ ，点 `Sign in`，用 GitHub 账号授权登录。
2. 进入控制台后点右上角 `New app`（或 `Create app`）。
3. 依次填写：
   - **Repository**：选刚才建的 `diabetes-prediction`
   - **Branch**：`main`（或 `master`，看你仓库默认分支）
   - **Main file path**：`src/app.py`   ← 关键，别填错
   - **App URL**（可选）：填一个好记的名字，比如 `diabetes-risk-prediction`
4. 点 `Advanced settings`，确认 Python version 选 `3.11` 或 `3.12`。
5. 点 `Deploy`。

等待 1–3 分钟，出现 `Your app is live` 就成了。
上方就是你的链接：`https://diabetes-risk-prediction.streamlit.app/`

---

## 常见问题

- **页面报错 "ModuleNotFoundError"**：说明 `requirements.txt` 没传到仓库根目录，
  回去确认它和 `src` 文件夹在同一层。
- **模型加载警告**：不影响使用。程序会自动用附带的数据现场重训，功能完全正常。
- **想改链接名字**：在 Streamlit Cloud 控制台点应用 → Settings → App URL 可改子域名。
- **想下线**：控制台点应用 → Settings → Delete app。
- **代码更新后自动同步**：以后往 GitHub 仓库推送新代码，网页会自动重新部署。

---

## 发给老师的话术

> 老师好，这是我们机器学习课程小组项目的在线演示链接：
> https://diabetes-risk-prediction.streamlit.app/
> 浏览器直接打开即可，支持填写身体指标实时预测，并展示数据分析、三种模型对比和项目说明。
