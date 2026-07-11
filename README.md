# LocalSense Website

LocalSense is a local-first focus tracking website. It uses the computer camera to estimate attention in real time from face landmarks, eye openness, gaze direction, and head posture. The main purpose is to help users review when they stayed focused, when attention dropped, and which physical cues caused the change.

## Main Experience

The website has two pages:

- Home introduces LocalSense, the privacy model, and the three work modes.
- Start Focusing opens the live camera view, starts collecting scores, draws charts, and produces a session summary when recording stops.

The interface is designed for a hackathon demo: it starts quickly, runs locally, and shows the important signal first. By default, the chart displays only the attention score. Users can turn on all metrics to compare attention with eye openness, gaze centering, head posture, mouth openness, smile, and brow tension.

## Work Modes

- Computer work: attention drops when the user looks away from the screen.
- Paper work: looking down is expected, so downward head posture is treated as focused.
- Mixed work: forward and downward posture are accepted, while looking left, right, or up reduces the score.

## Session Analysis

After the user stops recording, the analysis appears at the top of the focus page. It includes:

- Overall attention score.
- Percentage of focused time.
- Session duration.
- Time segments labeled as Focused, Slightly unfocused, or Unfocused.

The chart remains available after recording ends. It compresses the full session history into the chart width so users can inspect the whole timeline and toggle extra metrics.

## Privacy

LocalSense runs on the user's machine. The webcam stream is processed by the local Python server with MediaPipe and OpenCV. Frames and metrics are not uploaded to a cloud service.

## Technical Flow

1. `run.ps1` starts the local Python web server.
2. `src/localsense/web_server.py` serves the website and camera APIs.
3. `src/app/js/app.js` calls `/start`, `/metrics`, `/video`, and `/stop`.
4. `src/localsense/camera.py` opens the webcam.
5. MediaPipe detects face landmarks and blendshape scores.
6. `src/localsense/focus_core.py` converts those signals into quantitative metrics.
7. The frontend renders the live video, score chart, status timeline, and final session analysis.

## How to Run

```powershell
.\run.ps1
```

Then open:

```text
http://127.0.0.1:8765
```
