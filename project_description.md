# LocalSense Project Description

## Overview

LocalSense is a local-first focus analysis website that uses a regular laptop camera to help users understand the quality of their study or work sessions.

Most productivity tools only measure time. They can tell a user that they studied for 60 minutes, but they cannot explain whether the user was actually focused during those 60 minutes.

LocalSense tries to solve that gap. It observes visual signals such as eye openness, gaze direction, head posture, and simple facial cues, then converts them into explainable focus scores and a session timeline.

The webcam stream is processed locally on the user's computer. Raw video is not uploaded to the cloud.

## Core User Problem

Students and knowledge workers often spend long periods sitting at a desk without knowing how much of that time was truly productive.

A timer can record duration, but it cannot show:

- when the user started losing attention
- whether the user looked away from the task
- whether the user became tired
- whether the user was focused on a screen or on paper
- which time blocks were strong or weak

LocalSense turns a study session into a visible timeline, so users can review their attention pattern after they stop recording.

## Current Demo Flow

1. The user runs `.\run.ps1`.
2. The website opens at `http://127.0.0.1:8765`.
3. The user chooses a work mode: `Computer work`, `Paper work`, or `Mixed work`.
4. The user clicks start.
5. The camera opens and the page shows live video, focus score, chart, and status timeline.
6. The user stops the session.
7. LocalSense shows a session analysis with overall attention, focused time percentage, duration, and focus segments.

The default chart only shows the main attention score. Extra metrics can be turned on when the user wants to understand why the score changed.

## Iteration History

We built LocalSense step by step.

First, we only captured one webcam frame with OpenCV. This proved that the project could use a built-in computer sensor.

Then we changed the capture logic into a real-time loop. The backend now targets about 20 FPS with a 50ms processing interval.

After that, we added MediaPipe Face Landmarker to detect face landmarks, iris points, and blendshape scores. MediaPipe does not directly decide whether the user is focused. It only provides low-level visual signals.

Next, we converted raw states into quantitative scores, including:

- `attention_score`
- `eye_open_score`
- `gaze_center_score`
- `gaze_mode_score`
- `head_mode_score`
- `mouth_open_score`
- `smile_score`
- `brow_tension_score`

We also fixed early misjudgments. Looking slightly left or right no longer automatically means `looking-away`; the system now requires both gaze deviation and head deviation. Blinking also no longer creates a tired state; eyes must stay closed for about 800ms before the system marks `tired-like`.

Finally, we turned the prototype into a website with live video, charts, a timeline, and a final session analysis.

## Work Modes

Focus does not always mean looking at the screen.

LocalSense supports three modes:

| Mode | Use Case | Scoring Logic |
| --- | --- | --- |
| Computer work | coding, writing, online learning | looking at the screen and facing forward increases focus |
| Paper work | reading, writing notes, solving problems | looking downward and lowering the head increases focus |
| Mixed work | switching between screen and paper | forward and downward are accepted; left, right, and upward reduce focus |

This matters because many tools treat looking down as distraction, but for paper-based learning it is usually the correct focused behavior.

## Technical Architecture

The main pipeline is:

```text
webcam
-> OpenCV frame capture
-> MediaPipe Face Landmarker
-> face landmarks + iris points + blendshapes
-> focus_core.py metric calculation
-> web_server.py API and MJPEG video stream
-> app.js chart, timeline, and session analysis
```

Main files:

```text
run.ps1
models/face_landmarker.task
src/localsense/camera.py
src/localsense/focus_core.py
src/localsense/web_server.py
src/localsense/realtime_app.py
src/app/index.html
src/app/css/style.css
src/app/js/app.js
```

The backend uses Python standard library HTTP tools instead of Flask or FastAPI. This keeps the local demo smaller and easier to run.

## Core Algorithm

Eye state is calculated using both eye aspect ratio and MediaPipe blink blendshape scores.

```text
ear < 0.18 or blink > 0.55 => eyes closed
```

Gaze is estimated from iris position.

```text
horizontal ratio < 0.42 => left
horizontal ratio > 0.58 => right
otherwise => center
```

Head posture is estimated with OpenCV `solvePnP`, producing pitch, yaw, and roll.

The final attention score is:

```text
attention_score =
    gaze_mode_score * 0.38
  + eye_open_score * 0.34
  + head_mode_score * 0.18
  + (100 - mouth_open_score) * 0.04
  + (100 - brow_tension_score) * 0.04
  + (100 - smile_score) * 0.02
```

The highest weights are gaze direction and eye openness, because they are the strongest signals for this use case. Head posture is secondary. Facial expression signals only have small weights because they are easy to misinterpret.

## Session Analysis

When the user stops recording, LocalSense summarizes the whole session.

The backend classifies time blocks as:

```text
score >= 75 => Focused
score >= 55 => Slightly unfocused
score < 55 => Unfocused
```

The stopped session chart is compressed into about 20 points. Each point represents the average score of that time segment, so the user can still inspect the whole session even if the recording was long.

## Business Value

LocalSense has value because it gives users feedback that a normal timer cannot provide.

Potential users include students, exam takers, self-study room users, online learners, and knowledge workers.

The product can grow in several directions:

- a personal focus tracking app
- a privacy-friendly desktop productivity tool
- a self-study room add-on service
- an online learning platform plugin
- a local session report generator

The main advantage is low hardware cost. Users only need a normal webcam.

Another advantage is privacy. Since the analysis runs locally, LocalSense is easier to trust than a cloud camera monitoring product.

## Social Impact

LocalSense is designed for self-reflection, not surveillance.

Positive impact:

- helps users understand their attention patterns
- reduces wasted study time
- supports both screen-based and paper-based learning
- shows a privacy-friendly way to use computer vision
- gives users explainable feedback instead of a black-box judgment

The project also has risks. Camera-based analysis can become harmful if it is used as forced monitoring.

Our intended principles are:

- the user starts the session voluntarily
- the camera status is visible
- the user can stop at any time
- raw video is not uploaded
- scores should not be used to judge personality, effort, or ability
- visual labels such as `tired-like` or `frown-like` are not medical or psychological conclusions

## Validation

We verified the current prototype with:

```powershell
python -m py_compile src\localsense\camera.py src\localsense\focus_core.py src\localsense\realtime_app.py src\localsense\web_server.py
python -m src.localsense.realtime_app --self-check
node --check src\app\js\app.js
```

The local API flow has also been checked:

- `/start` starts recording
- `/metrics` returns live status and scores
- `/video` streams live frames
- `/stop` returns session analysis and compressed history

Paper mode logic was checked separately:

```text
paper_down attention = 100.0
paper_not_down attention = 71.5
```

This confirms that looking down during paper work increases focus instead of lowering it.

## Current Limits

LocalSense is still an MVP.

Current limits:

- thresholds are based on engineering judgment, not large user studies
- poor lighting can reduce accuracy
- camera angle affects gaze and head estimation
- glasses reflection may affect iris detection
- the project still requires a local Python environment
- long-term history and report export are not implemented yet

## Next Steps

The next improvements are:

- add a short calibration step before each session
- save multiple sessions for weekly trend analysis
- export session reports
- package the project as a desktop app
- test the scoring rules with more real users

## Summary

LocalSense turns a normal webcam into a local focus analysis tool.

It has a complete working loop:

```text
camera capture
-> face and gaze detection
-> score calculation
-> live visualization
-> session analysis
```

The main value is not only measuring study time, but helping users understand study quality.
