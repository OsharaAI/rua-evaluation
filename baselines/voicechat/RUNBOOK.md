# Running NVIDIA Nemotron VoiceChat

Talk to an 11B full-duplex speech model (speech in → speech out, with tool
calling) running on a remote GPU box, from your own laptop.

Everything is already installed on the shared filesystem. You do not need to
download models, build anything, or install Python packages on the server.

---

## What you need first

- SSH access to the GPU box (your public key must be on it — ask if unsure)
- Python 3 on your laptop (only to serve a local HTML page)
- Chrome or Edge (Safari's mic handling is less reliable here)

**The box IP changes** whenever the instance is recreated. Get the current one
from the team, then add to `~/.ssh/config`:

```
Host gpu-box
    HostName <CURRENT_IP>
    User ubuntu
    IdentityFile ~/.ssh/<your_key>
```

---

## Step 1 — Start the server (on the box)

```bash
ssh gpu-box
cd $PROJECT_ROOT
setsid nohup bash build_and_serve.sh > /dev/null 2>&1 &
```

Takes about **3 minutes**. Watch it:

```bash
tail -f $PROJECT_ROOT/nemotron-voicechat/build_serve.log
```

Wait for:

```
=== LIVE: ws://localhost:9000/v1/realtime ===
```

Confirm any time with:

```bash
curl http://localhost:9000/v1/realtime/health
# {"status":"ok", ... "triton_status":"ready" ...}
```

**Check nobody else is already using it first** — it fits one instance on the
GPU, and only supports 8 simultaneous conversations:

```bash
sudo docker ps            # is nemotron-labs-voicechat already up?
```

If it is already running, skip to Step 2 — don't start a second one.

---

## Step 2 — Tunnel it to your laptop

In a **new terminal on your laptop**, leave this running:

```bash
ssh -N -L 9000:127.0.0.1:9000 gpu-box
```

No output means it is working. The model is now at `localhost:9000` on your machine.

---

## Step 3 — Open the voice UI

Fetch the page once:

```bash
mkdir -p ~/voicechat && cd ~/voicechat
scp gpu-box:$PROJECT_ROOT/nemotron-voicechat/voicechat_ui.html .
python3 -m http.server 8080 --bind 127.0.0.1
```

Then open **<http://localhost:8080/voicechat_ui.html>**, click **Connect & Talk**,
allow the microphone, and start speaking.

> Open it through `http://localhost`, **not** by double-clicking the file.
> Browsers only allow microphone access on a secure origin, and `file://` is not one.

You should see your words and the model's replies appear as live transcripts,
and hear it speak back. Try asking *"what's the weather in Paris?"* — it will
call a real weather tool and answer from the result.

---

## When you're done

Free the GPU for everyone else:

```bash
ssh gpu-box "sudo docker rm -f nemotron-labs-voicechat"
```

Then Ctrl-C the tunnel and the local web server.

---

## Troubleshooting

**"REMOTE HOST IDENTIFICATION HAS CHANGED"**
Expected — the box gets recycled IPs. Clear the stale entry and reconnect:
```bash
ssh-keygen -R <CURRENT_IP>
```

**UI says "connection failed" / "is the SSH tunnel up?"**
The tunnel in Step 2 isn't running, or the server isn't healthy yet. Check:
```bash
curl http://localhost:9000/v1/realtime/health
```

**Microphone permission denied**
You opened the file directly instead of via `http://localhost:8080`.

**It connects but says nothing back**
Likely more than 8 conversations at once — the server silently drops sessions
beyond that limit without reporting an error. Ask who else is connected.

**Server won't start / `unknown or invalid runtime name: nvidia`**
The box was rebuilt. Run once:
```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo docker pull nvcr.io/nim/nvidia/nemotron-labs-voicechat:latest
```

---

## Good to know

- **8 simultaneous users maximum**, hard limit — beyond that sessions fail silently
- Response latency is about **0.4–0.9 seconds**
- It runs on **one GPU**; the model stays loaded between conversations
- **It will confidently make things up** if asked about facts it wasn't given —
  don't treat its answers as reliable without grounding
- The GPU box costs money per hour, so shut the container down when finished
