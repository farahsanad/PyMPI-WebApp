# ✅ webapp.py (المعدّل لدعم Task 7 مع القيم اليدوية)
from flask import Flask, render_template, request
import subprocess
import os
from werkzeug.utils import secure_filename
import shutil
import sys

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = "mpi_webapp/uploads"
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ✅ Robust Python path resolution
python_path = shutil.which("python")
if not python_path or not os.path.exists(python_path.lower()):
    python_path = sys.executable
python_path = python_path.lower()

@app.route('/', methods=['GET', 'POST'])
def index():
    output = ""

    if request.method == 'POST':
        task = request.form.get('task')
        processes = request.form.get('processes')

        if not task or not processes:
            output = "Please select task and process count."
            return render_template('index.html', output=output)

        script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tasks", "alltasks.py"))

        cmd = [
            "mpiexec", "-n", processes,
            python_path, script_path,
            "--task", task
        ]


        if task == "1":
            nums = request.form.get("numbers")
            if nums:
                cmd += ["--nums", nums]

        if task == "3":
            filter_type = request.form.get("filter")
            if filter_type:
                cmd += ["--filter", filter_type]

        if task == "5":
            keyword = request.form.get("keyword")
            if keyword:
                cmd += ["--keyword", keyword]

        if task == "7":
            a_rows = request.form.get("a_rows")
            a_cols = request.form.get("a_cols")
            b_rows = request.form.get("b_rows")
            b_cols = request.form.get("b_cols")
            a_values = request.form.get("a_values")
            b_values = request.form.get("b_values")

            if not (a_rows and a_cols and b_rows and b_cols and a_values and b_values):
                output = "[X] Please enter all matrix dimensions and values."
                return render_template('index.html', output=output)

            cmd += [
                "--a_rows", a_rows,
                "--a_cols", a_cols,
                "--b_rows", b_rows,
                "--b_cols", b_cols,
                "--a_values", a_values,
                "--b_values", b_values
            ]

        uploaded_file = request.files.get('file')
        if uploaded_file and uploaded_file.filename != '':
            filename = secure_filename(uploaded_file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            uploaded_file.save(filepath)
            cmd += ["--file", filepath]

        try:
            process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            stdout, stderr = process.communicate(timeout=60)
            output = stdout
            if stderr:
                output += "\n[Errors]\n" + stderr
        except subprocess.TimeoutExpired:
            process.kill()
            output = "[X] Task execution timed out."
        except Exception as e:
            output = f"[X] Execution error: {e}"
            output += "\n\n[DEBUG INFO]"
            output += f"\n- Current Working Dir: {os.getcwd()}"
            output += f"\n- Script Path: {script_path}"
            output += f"\n- Script Exists: {os.path.exists(script_path)}"
            output += f"\n- Python Path: {python_path}"
            output += f"\n- Command: {' '.join(cmd)}"

    return render_template('index.html', output=output)

if __name__ == '__main__':
    app.run(debug=True)



# python app/webapp.py
