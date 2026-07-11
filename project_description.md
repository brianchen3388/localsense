# LocalSense 项目说明

## 1. 项目简介

LocalSense 是我们做的一个本地专注度分析网站。

它使用电脑自带摄像头，实时观察用户学习或工作时的面部状态、眼睛状态、视线方向和头部姿态。

系统不会把摄像头画面上传到云端，而是在本机完成识别、计算和分析。

我们想解决的问题是：很多学习工具只能告诉用户“学了多久”，但不能告诉用户“这段时间到底有多专注”。

比如一个人坐在电脑前 60 分钟，计时器会认为他学习了 60 分钟。

但真实情况可能是前 20 分钟很专注，中间 10 分钟频繁走神，后面又因为疲劳导致效率下降。

LocalSense 想把这种过程记录下来，让用户结束后能看到自己什么时候专注、什么时候不专注，以及分数变化可能来自哪些身体信号。

## 2. 为什么做这个项目

我们自己在学习、写代码、看资料时，经常会发现一个问题：坐了很久不代表真的高效。

传统工具通常只记录时间，或者通过屏蔽网站、强制监督来管理用户。

这两类工具都有局限。

计时工具不知道用户是否真的在专注。

强监督工具又容易带来压力和隐私问题。

所以我们想做一个更轻量的工具：

- 用户主动开启。
- 用户可以随时停止。
- 视频在本地处理。
- 结束后给用户一份可以复盘的分析。
- 不用单次分数评价一个人的能力或态度。

LocalSense 的重点不是监控别人，而是帮助用户理解自己的学习状态。

## 3. 当前功能

现在 LocalSense 已经可以在本机运行。

启动命令是：

```powershell
.\run.ps1
```

默认打开地址：

```text
http://127.0.0.1:8765
```

网站有两个主要页面：

- Home
- Start Focusing

Home 页面介绍项目用途、隐私方式和工作模式。

Start Focusing 页面是真正的检测界面。

用户点击开始后，系统会打开摄像头，并实时显示：

- 摄像头画面。
- 当前专注度。
- 当前眼睛、视线、头部和表情状态。
- 专注度图表。
- 状态时间线。

用户点击停止后，页面会显示 session analysis，包括：

- 综合专注度。
- 专注时间比例。
- 本次记录时长。
- 专注、稍微不专注、明显不专注的时间段。

停止后图表不会消失，用户仍然可以查看整段记录的趋势，也可以打开详细指标。

## 4. 项目迭代过程

### 4.1 摄像头截图

项目最开始只做了一件事：确认电脑摄像头能被程序调用。

我们用 OpenCV 打开默认摄像头，读取一帧画面，并保存到本地 `captures` 文件夹。

对应文件是：

```text
src/localsense/camera.py
```

这一步验证了项目能使用电脑自带传感器。

### 4.2 实时视频

单张图片只能证明摄像头可用，不能做专注度分析。

所以我们把逻辑改成持续读取摄像头帧。

最初目标是每 100ms 截取一次图像，后面改成约 20 FPS。

后端默认参数是：

```text
--interval-ms 50
```

这样用户能看到接近实时的视频和分数变化。

### 4.3 加入人脸模型

只读取图像还不够，我们还需要知道人脸、眼睛、嘴巴和头部方向。

所以我们加入了 MediaPipe Face Landmarker。

模型文件是：

```text
models/face_landmarker.task
```

它可以输出人脸关键点、虹膜关键点和表情 blendshape 分数。

模型不直接判断“专注”或“不专注”，它只提供底层视觉信号。

真正的专注度计算由 `focus_core.py` 完成。

### 4.4 状态量化

一开始我们只识别人脸状态，但标签不够精细。

比如“稍微偏左”和“明显看向左边”不应该被当成一样。

所以我们把状态转成 0 到 100 的分数。

当前主要指标包括：

| 指标 | 含义 |
| --- | --- |
| `attention_score` | 综合专注度 |
| `eye_open_score` | 眼睛睁开程度 |
| `gaze_center_score` | 视线居中程度 |
| `gaze_mode_score` | 按工作模式调整后的视线分 |
| `head_mode_score` | 按工作模式调整后的头部姿态分 |
| `mouth_open_score` | 嘴巴张开程度 |
| `smile_score` | 微笑程度 |
| `brow_tension_score` | 眉部紧张程度 |

分数化之后，前端可以实时画图，后端也可以生成 session analysis。

### 4.5 修正 looking-away 误判

早期版本中，只要视线稍微偏左或偏右，就可能被判断为 looking-away。

这个判断太严格，因为用户看屏幕时眼睛也会自然移动。

后来我们把判断改成多个条件同时满足：

```text
gaze in {left, right}
and gaze_center_score < 60
and head_forward_score < 80
```

也就是说，只有眼睛明显偏离，并且头部也没有朝向屏幕，才认为用户 looking-away。

这样可以减少正常看屏幕时的误判。

### 4.6 修正眨眼误判疲劳

早期版本还有一个问题：用户只要眨眼，就可能被识别为 tired-like。

但眨眼是正常行为，不应该等于疲劳。

所以我们加入了持续时间门控。

现在只有当眼睛闭合持续超过默认 800ms 时，才会标记为：

```text
tired-like
```

普通眨眼不会单独记录，也不会立刻影响状态判断。

### 4.7 实时图表和时间线

当每一帧都有分数后，我们把分数画到网页上。

默认图表只显示 `attention_score`，让用户先看到最重要的信息。

如果用户打开详细指标，就可以查看其他分数。

我们还加入了 timeline，用颜色记录每个时间点的状态。

鼠标放在图表上时，会显示当时的时间和专注度。

鼠标放在 timeline 上时，会显示当时的时间和状态。

### 4.8 做成网站

原来项目只是 Python 脚本和 OpenCV 窗口。

后来我们把它做成网站，前端在 `src/app`，后端在 `src/localsense`。

用户不需要看命令行输出，只需要打开网页并点击按钮。

这让项目更像一个真实产品，而不是单纯算法 demo。

### 4.9 三种工作模式

我们发现专注度不能只按“是否看屏幕”判断。

很多学习场景不是一直看电脑。

比如做题、看书、写笔记时，低头反而是专注状态。

所以我们加入了三种模式：

| 模式 | 适合场景 | 判断方式 |
| --- | --- | --- |
| Computer work | 编程、写文档、看网课 | 看屏幕和头朝前更高分 |
| Paper work | 看书、写题、做笔记 | 眼睛向下和低头更高分 |
| Mixed work | 屏幕和纸面混合 | 向前和向下都可以，左右或向上扣分 |

这个改动让项目更符合真实学习行为。

### 4.10 停止后分析

用户停止记录后，系统会分析整段 session。

它会把专注度分成：

```text
Focused
Slightly unfocused
Unfocused
```

判断规则是：

```text
score >= 75  => Focused
score >= 55  => Slightly unfocused
score < 55   => Unfocused
```

停止后的图表会按总时长压缩成约 20 个节点，每个节点取对应时间段的平均值。

这样不管用户记录 1 分钟还是 30 分钟，图表都能展示完整趋势。

## 5. 技术架构

LocalSense 的整体链路是：

```text
摄像头
-> OpenCV 读取视频帧
-> MediaPipe 检测人脸关键点和 blendshape
-> focus_core.py 计算指标
-> web_server.py 提供 API 和视频流
-> app.js 渲染图表、timeline 和分析结果
```

主要文件结构：

```text
localsense/
  README.md
  requirements.txt
  run.ps1
  models/face_landmarker.task
  src/app/index.html
  src/app/css/style.css
  src/app/js/app.js
  src/localsense/camera.py
  src/localsense/focus_core.py
  src/localsense/realtime_app.py
  src/localsense/web_server.py
```

`camera.py` 负责打开摄像头。

Windows 下使用 `cv2.CAP_DSHOW`，可以减少摄像头启动慢或打不开的问题。

`focus_core.py` 是核心算法文件。

它负责计算眼睛睁开程度、视线方向、头部姿态、嘴巴状态、微笑程度、眉部紧张程度，并根据工作模式计算专注度。

`web_server.py` 是本地 Web 后端。

它使用 Python 标准库 `ThreadingHTTPServer` 和 `BaseHTTPRequestHandler`，没有额外引入 Flask 或 FastAPI。

这样可以减少依赖，让项目更容易在本机跑起来。

`app.js` 是前端主要逻辑。

它负责请求 `/start`、`/metrics`、`/video` 和 `/stop`，并绘制图表、timeline 和 session analysis。

## 6. 后端 API

当前后端主要有四个接口：

| 接口 | 方法 | 作用 |
| --- | --- | --- |
| `/start` | POST | 开始摄像头检测 |
| `/metrics` | GET | 获取当前分数、状态和历史 |
| `/video` | GET | 返回实时 MJPEG 视频流 |
| `/stop` | POST | 停止检测并生成分析 |

`/start` 会接收工作模式：

```json
{
  "mode": "computer"
}
```

mode 可以是 `computer`、`paper` 或 `mixed`。

`/metrics` 会返回当前运行状态、FPS、当前分数、状态颜色、历史数据和分析结果。

`/video` 使用 MJPEG 视频流，前端可以直接放进图片标签里显示。

`/stop` 会停止后台 worker，并返回 session analysis 和压缩后的 history。

## 7. 核心算法

### 7.1 眼睛状态

眼睛状态使用两种信号：

- 眼睛关键点计算出的 EAR。
- MediaPipe blendshape 中的 blink 分数。

EAR 可以理解为：

```text
眼睛上下距离 / 眼睛左右宽度
```

当前判断：

```text
ear < 0.18 or blink > 0.55 => closed
```

`eye_open_score` 越高，说明眼睛越稳定睁开。

### 7.2 视线方向

系统使用虹膜关键点判断视线。

水平视线：

```text
ratio < 0.42 => left
ratio > 0.58 => right
otherwise => center
```

垂直视线：

```text
ratio < 0.42 => up
ratio > 0.58 => down
otherwise => center
```

Computer work 更关注 center。

Paper work 更关注 down。

### 7.3 头部姿态

头部姿态使用 OpenCV 的 `solvePnP`。

系统根据人脸关键点估计 pitch、yaw 和 roll。

判断规则是：

```text
yaw < -12   => left
yaw > 12    => right
pitch < -12 => down
pitch > 12  => up
otherwise   => forward
```

### 7.4 表情辅助信号

系统还会计算嘴巴张开、smile-like、frown-like 和 tired-like。

这些不会主导专注度，只作为辅助指标。

原因是表情很容易被误解。

比如皱眉可能是不开心，也可能是认真思考。

### 7.5 专注度公式

当前公式是：

```text
attention_score =
    gaze_mode_score * 0.38
  + eye_open_score * 0.34
  + head_mode_score * 0.18
  + (100 - mouth_open_score) * 0.04
  + (100 - brow_tension_score) * 0.04
  + (100 - smile_score) * 0.02
```

权重设计思路是：视线方向和眼睛闭合最重要，其次是头部朝向，表情和嘴部只做轻微影响。

## 8. MediaPipe 的使用方式

MediaPipe 是一个本地视觉识别工具。

我们使用的是 Face Landmarker。

它不是直接告诉我们“这个人专不专注”。

它提供的是更底层的数据：人脸点位、虹膜点位和表情 blendshape 分数。

我们再用这些数据计算自己的专注度。

加载配置包括：

```text
running_mode = VIDEO
num_faces = 1
output_face_blendshapes = True
```

选择本地模型的原因是：摄像头画面比较敏感，本地处理延迟更低，现场演示也不依赖云端网络。

## 9. 前端可视化

前端默认只显示综合专注度。

如果用户想看原因，可以打开详细指标。

图表 y 轴默认是：

```text
40 - 100
```

如果当前显示的指标低于 40，y 轴最低值会自动降到那个最低值。

timeline 用颜色显示状态变化。

用户可以通过 hover 查看具体时间点。

结束后图表会保留整段 session 的压缩结果。

## 10. 商业价值

LocalSense 的商业价值来自三个点。

第一，普通用户有真实需求。

很多学生和知识工作者都想知道自己学习时到底有没有专注。

现在他们通常只能看学习时长。

LocalSense 可以告诉用户哪段时间最专注、哪段时间开始分心、是否经常看向旁边、是否有明显疲劳。

第二，不需要额外硬件。

很多注意力检测设备需要眼动仪或可穿戴设备。

这些设备成本高，也不适合日常使用。

LocalSense 只需要普通摄像头，更容易进入真实学习场景。

第三，本地隐私是优势。

摄像头产品最大的问题是信任。

如果后续做成桌面应用或浏览器插件，可以继续保持不上传原始视频，只保存统计结果。

潜在方向包括：

- 个人学习效率工具。
- 自习室增值服务。
- 在线学习平台插件。
- 桌面端本地专注度报告。

## 11. 社会影响

LocalSense 希望带来的影响不是“监督别人”，而是“帮助自己复盘”。

正面影响包括：

- 帮助学生理解自己的注意力节奏。
- 减少无效学习时间。
- 让纸笔学习也能被正确识别。
- 展示一种本地隐私友好的 AI 使用方式。
- 帮助用户用数据调整学习方法。

我们也意识到这个项目有风险。

摄像头分析如果被滥用，可能变成压力很大的监控工具。

所以 LocalSense 应该坚持几个原则：

- 用户主动开启。
- 明确显示摄像头正在使用。
- 可以随时停止。
- 默认不上传视频。
- 不用单次分数评价一个人的能力或态度。
- 不把表情识别当作心理判断。

例如 `tired-like` 只是表示视觉上类似疲劳，不代表医学判断。

`frown-like` 只是表示眉部紧张，不代表情绪结论。

## 12. 已完成的验证

Python 文件可以编译通过：

```powershell
python -m py_compile src\localsense\camera.py src\localsense\focus_core.py src\localsense\realtime_app.py src\localsense\web_server.py
```

核心逻辑 self-check 通过：

```powershell
python -m src.localsense.realtime_app --self-check
```

前端 JS 语法检查通过：

```powershell
node --check src\app\js\app.js
```

本地 API 验证过：

- `/` 可以打开。
- `/css/style.css` 可以加载。
- `/js/app.js` 可以加载。
- `/start` 可以启动。
- `/metrics` 可以返回实时状态。
- `/stop` 可以停止并返回分析。
- 停止后 history 会压缩成约 20 个节点。

纸笔模式也做过逻辑验证：

```text
paper_down attention = 100.0
paper_not_down attention = 71.5
```

这说明低头看纸在 paper work 中确实会得到更高专注度。

## 13. 当前限制

LocalSense 现在还是 MVP。

主要限制包括：

- 阈值主要来自工程经验，还没有大规模用户数据校准。
- 光照太暗会影响检测。
- 摄像头角度太偏会影响眼睛和头部判断。
- 戴眼镜反光可能影响虹膜识别。
- 当前需要本地 Python 环境。
- 还没有长期历史记录。
- 还没有导出报告。
- 还没有个性化校准。

这些不是不能解决的问题，但需要更多测试和迭代。

## 14. 下一步计划

第一，增加校准流程。

不同人的坐姿、摄像头角度和屏幕位置不一样。

如果用户开始前能完成一次 10 秒校准，分数会更稳定。

第二，保存多次 session。

现在系统更关注单次分析。

后续可以加入每周趋势，让用户看到自己的注意力是否改善。

第三，打包成更容易运行的应用。

现在需要 Python 环境。

如果做成桌面应用，普通用户会更容易使用。

## 15. 总结

LocalSense 从一个摄像头截图小功能，迭代成了一个完整的本地专注度分析网站。

它现在已经打通了：

```text
摄像头采集
-> 人脸关键点识别
-> 眼睛/视线/头部/表情量化
-> 专注度计算
-> 实时图表
-> 停止后分析
```

我们认为这个项目的价值在于：

- 它解决的是学习质量问题，不只是学习时长问题。
- 它使用普通摄像头，不需要额外硬件。
- 它默认本地处理，更适合隐私敏感场景。
- 它支持屏幕、纸笔和混合三种真实工作方式。
- 它给出的不是黑盒判断，而是可解释的指标和时间线。

目前它还不是成熟产品，但已经是一个可以运行、可以演示、可以继续扩展的原型。
