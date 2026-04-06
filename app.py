from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import uuid
import threading
import requests
import json
from translator import process_pdf_translation

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Global store to keep track of file progress and completed files
# status structure: { "id": "uuid", "filename": "doc.pdf", "status": "waiting"|"running"|"done"|"error", "progress": 0, "total": 100, "result_file": "" }
tasks = {}
# Array of task IDs in the order they were added
task_queue = []
worker_thread = None


def get_next_task():
    for tid in task_queue:
        if tasks[tid]["status"] == "waiting":
            return tid
    return None


def translation_worker():
    while True:
        tid = get_next_task()
        if not tid:
            break

        task = tasks[tid]
        task["status"] = "running"
        input_pdf = os.path.join(UPLOAD_FOLDER, task["filename"])
        output_filename = f"translated_{task['filename']}"
        output_pdf = os.path.join(OUTPUT_FOLDER, output_filename)

        # update function injected into translator
        def update_progress(current, total):
            if total > 0:
                task["progress"] = int((current / total) * 100)
            else:
                task["progress"] = 0

        # try reading endpoint and batch_size
        endpoint_url = task.get(
            "endpoint_url", "http://dhlee04.iptime.org:11434/v1/chat/completions"
        )
        model_name = task.get("model", "gpt-oss:120b")
        batch_size = task.get("batch_size", 3)

        try:
            process_pdf_translation(
                input_pdf,
                output_pdf,
                endpoint_url=endpoint_url,
                batch_size=batch_size,
                model_name=model_name,
                progress_callback=update_progress,
            )
            task["status"] = "done"
            task["progress"] = 100
            task["result_file"] = output_filename
        except Exception as e:
            print(f"Error translating {input_pdf}: {e}")
            task["status"] = "error"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_file():
    if "files[]" not in request.files:
        return jsonify({"error": "No file part"}), 400

    files = request.files.getlist("files[]")
    if not files:
        return jsonify({"error": "No selected file"}), 400

    endpoint_url = request.form.get(
        "endpoint", "http://dhlee04.iptime.org:11434/v1/chat/completions"
    )
    model_name = request.form.get("model", "gpt-oss:120b")
    # Using 3 as default batch size if not provided or empty
    batch_size = int(request.form.get("batch_size", 3))

    added_tasks = []
    for file in files:
        if file.filename == "":
            continue

        filename = file.filename
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        task_id = str(uuid.uuid4())
        tasks[task_id] = {
            "id": task_id,
            "filename": filename,
            "status": "waiting",
            "progress": 0,
            "total": 100,
            "result_file": "",
            "endpoint_url": endpoint_url,
            "model": model_name,
            "batch_size": batch_size,
        }
        task_queue.append(task_id)
        added_tasks.append(task_id)

    return jsonify({"success": True, "tasks": added_tasks})


@app.route("/start", methods=["POST"])
def start_translation():
    global worker_thread
    if worker_thread is None or not worker_thread.is_alive():
        worker_thread = threading.Thread(target=translation_worker)
        worker_thread.start()
        return jsonify({"success": True, "message": "Started translation process."})
    else:
        return jsonify(
            {"success": True, "message": "Translation process is already running."}
        )


@app.route("/status", methods=["GET"])
def get_status():
    status_list = [tasks[tid] for tid in task_queue]
    return jsonify({"tasks": status_list})


@app.route("/test_endpoint", methods=["POST"])
def test_endpoint():
    data = request.json
    url = data.get("endpoint", "")
    model = data.get("model", "gpt-oss:120b")
    if not url:
        return jsonify({"success": False, "message": "Missing endpoint URL"})

    # Just sending a simple ping payload
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0.0,
        "stream": False,
    }
    try:
        r = requests.post(
            url, json=payload, headers={"Content-Type": "application/json"}, timeout=5
        )
        if r.status_code == 200:
            return jsonify(
                {"success": True, "message": "Endpoint is working perfectly!"}
            )
        else:
            return jsonify(
                {
                    "success": False,
                    "message": f"Endpoint returned status code {r.status_code}",
                }
            )
    except Exception as e:
        return jsonify({"success": False, "message": f"Failed to reach endpoint: {e}"})


@app.route("/download/<filename>", methods=["GET"])
def download_file(filename):
    return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
