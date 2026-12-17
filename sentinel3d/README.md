# SENTINEL 3D — Cloud CPU Deployment

This repository separates the SENTINEL 3D project into:

- `frontend/` — a static surveillance dashboard for Vercel, styled to follow the supplied screenshots.
- `backend/app.py` — the existing Python surveillance engine and API, modified to accept webcam frames from the browser and run on a CPU cloud service.
- `arduino/sentinel_arduino.ino` — firmware for the Arduino LED, buzzer and servo output protocol.
- `Dockerfile` — container build used by the Python cloud service.

The original engine's YOLO person/animal detection, person segmentation, InsightFace matching, people database, click-to-select crops, manual saves and CSV event logging are retained. The cloud version changes the camera input: a browser obtains permission for the user's local webcam and sends JPEG frames to the backend. The backend does not attempt to open camera index `0` on the cloud host.

## Important deployment notes

1. **This is CPU inference, not GPU inference.** Detection will be slower than a GPU. The frontend initially sends a 640-pixel-wide frame about 2.8 times per second to keep CPU use manageable.
2. **Do not use a 512 MB free backend plan for the full model stack.** YOLO, InsightFace and OpenVINO require substantially more RAM. Start with at least 2 CPU / 4 GB RAM and monitor memory and CPU usage. A larger service may be required for reliable continuous use.
3. **Use a persistent disk.** People records, face-reference images, saved crops/segments, CSV logs and cached models are written under `SENTINEL_DATA_DIR`. If the hosting service has an ephemeral filesystem, these files can disappear after redeployment or restart.
4. **Arduino is connected to the user's browser computer, not the cloud server.** On supported Chrome/Edge browsers, use the dashboard's **Connect Arduino (USB)** button. The browser Web Serial API requires a secure HTTPS page and a user gesture. The cloud server cannot directly access your PC's `COM4` port.
5. **Voice alerts play in the user's browser.** The cloud server does not speak through the user's PC speakers.
6. **RGB webcam is the active browser feed in this version.** The IR(R), IR(L) and thermal tiles are shown as standby until separate browser capture inputs are configured.

## 1. Upload this project to GitHub

1. Download and extract the project ZIP.
2. Create a new GitHub repository, for example `sentinel3d-cloud`.
3. Upload the contents of the extracted folder (the `Dockerfile`, `backend`, `frontend`, `arduino`, and other root files must be at the repository root).
4. Commit the files to the `main` branch.

Do not upload `sentinel_3d_data`, trained model weights, face images or personal surveillance recordings to a public GitHub repository.

## 2. Deploy the Python backend on Render

1. Open [Render](https://render.com/) and choose **New → Web Service**.
2. Connect the GitHub repository you just created.
3. Select **Docker** as the runtime. Set the Dockerfile path to `./Dockerfile` and leave the build context at the repository root.
4. Choose a paid CPU instance with at least 2 CPU and 4 GB RAM as a starting point. The first deployment downloads AI packages and models and can take time. A free 512 MB instance is not suitable for this full AI stack.
5. Add a persistent disk. Set its mount path to `/var/data`; 10 GB is a sensible starting size for model caches, face-reference images, saved images and logs.
6. Add these environment variables:

| Variable | Value |
|---|---|
| `SENTINEL_DATA_DIR` | `/var/data` |
| `SENTINEL_ACCESS_PASSWORD` | Create your own strong dashboard password |
| `SENTINEL_SECRET_KEY` | Generate a long random secret (see command below) |
| `FRONTEND_ORIGIN` | Your exact Vercel site origin, e.g. `https://your-project.vercel.app` |
| `SENTINEL_MODEL` | `yolo26n-seg.pt` |
| `SENTINEL_YOLO_BACKEND` | `OpenVINO` |
| `SENTINEL_CPU_THREADS` | `2` |

Generate a secret on Windows PowerShell or any terminal with Python:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Use the generated value as `SENTINEL_SECRET_KEY`. Do not put the password or secret in GitHub or in the frontend JavaScript.

7. Deploy the service. When it is ready, copy its HTTPS URL, for example `https://your-service.onrender.com`.
8. Check the health URL in a browser: `https://your-service.onrender.com/api/health`. It should return JSON with `ok: true`.

If OpenVINO export is not compatible with the available model build, the backend falls back to PyTorch CPU for YOLO instead of abandoning model startup. You can also choose **PyTorch** under YOLO runtime in the dashboard.

## 3. Deploy the dashboard on Vercel

1. Open [Vercel](https://vercel.com/) and import the same GitHub repository.
2. In project settings, set **Root Directory** to `frontend`.
3. Choose **Other** / no framework preset. This is a static HTML/CSS/JavaScript frontend; it is not a Python Vercel function.
4. Deploy the project. Copy the HTTPS Vercel domain, for example `https://your-project.vercel.app`.
5. Return to the Render backend settings and set `FRONTEND_ORIGIN` to that exact Vercel origin (no path or trailing slash). Redeploy the backend if you change this value.

You do not need a Vercel Python entrypoint, Streamlit command, or `Procfile` for the frontend. The Python engine runs on Render.

## 4. Open and use SENTINEL 3D

1. Open your Vercel HTTPS URL in Chrome or Edge.
2. On the sign-in screen enter the Render backend URL and the `SENTINEL_ACCESS_PASSWORD` you set on Render.
3. Select your browser webcam in **RGB camera index / device**.
4. Set the segmentation model, YOLO runtime, confidence and face-match threshold. The initial defaults match the supplied screenshots: YOLO26n segmentation, OpenVINO, confidence `0.40`, and face threshold `0.42`.
5. Press **Start Surveillance** and allow browser camera permission. The AI engine starts on the cloud CPU; the first start may be slower because model weights and InsightFace assets need to download.
6. Upload reference photos under **Person Database** to enroll known people. Enter both a person name and batch/ID.
7. Click a person in the RGB feed to freeze their face/body/segmentation crops. Press `S` or **Save Image (S)** to save the selected images and add the event to the CSV.
8. Use **Download Event CSV** to export the event log.
9. To connect the Arduino, connect it to the same computer running the browser and press **Connect Arduino (USB)**. Choose the COM port in the browser permission dialog. The serial speed is 9600 baud.

## Arduino command protocol

| Serial value | Meaning | Output |
|---|---|---|
| `0` | Clear | LED and buzzer off; servo returns home after delay |
| `1` | Known person | Green LED on; servo gate opens |
| `2` | Unknown person | Buzzer sounds for up to 5 seconds; servo stays home |
| `3` | Known and unknown both present | Green LED on, buzzer sounds, servo gate opens |

The supplied firmware uses LED pin D9, active buzzer pin D8 and servo signal pin D6. Check your wiring and power supply before connecting the board. The sketch is included for convenience; upload it to the Arduino using Arduino IDE or another compatible uploader before connecting from the browser.

## Data storage

With a Render disk mounted at `/var/data`, the backend stores:

```text
/var/data/
  known_people/
    people.json
    images/
  manually_saved/
  models/
    openvino/
  sentinel_events.csv
```

Keep the persistent disk attached to the backend service. A disk is not included in the GitHub repository and should not be made publicly accessible.

## Troubleshooting

- **Login says server password is not configured:** add `SENTINEL_ACCESS_PASSWORD` to Render environment variables and redeploy.
- **CORS error in the browser:** set `FRONTEND_ORIGIN` to the exact Vercel origin, including `https://`, then redeploy the backend.
- **Backend health URL is unavailable:** check the Render deploy and runtime logs. Confirm the Dockerfile path is `./Dockerfile` and the Docker build context is the repository root.
- **AI startup fails or the service restarts:** inspect Render logs and memory usage. Increase CPU/RAM; do not expect the full model stack to run in a 512 MB free instance.
- **Webcam does not start:** open the Vercel HTTPS page in Chrome/Edge, allow camera permission, and verify the camera is not being used by another application.
- **Arduino connect button is unavailable:** use Chrome or Edge on the computer physically connected to the board. The page must be HTTPS; the cloud backend cannot open a local serial port itself.
- **Detection feels slow:** CPU processing is inherently slower than GPU processing. Use the nano segmentation model, keep the capture resolution modest, and avoid increasing the frame rate until you confirm the service can sustain it.

## Security and privacy

The backend protects all operational API routes with a signed 12-hour session token obtained after password login. Keep `SENTINEL_ACCESS_PASSWORD` and `SENTINEL_SECRET_KEY` private, restrict `FRONTEND_ORIGIN` to your Vercel domain, and use HTTPS. The dashboard uses browser memory for the session token; signing out clears it. Face reference images and captured people images are sensitive data, so use a private repository and restrict access to your cloud service and storage.
