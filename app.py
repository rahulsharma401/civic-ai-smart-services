"""
AI Smart Civic Services - Flask API
====================================
Reference flow:
Citizen/Admin UI -> Flask API -> ComplaintManager -> AIAnalyzer -> DatabaseManager -> Admin Dashboard

Run locally:
    python3 app.py
Then open http://localhost:5000/  (citizen form)
and   http://localhost:5000/admin (admin dashboard)
"""
from flask import Flask, request, jsonify, send_from_directory
from models.complaint_manager import ComplaintManager
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import os
app = Flask(__name__, static_folder="static")
manager = ComplaintManager()
# ---------- AI Chatbot ----------

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    print("WARNING: HF_TOKEN not found. Chatbot will not work.")

chat_client = InferenceClient(
    api_key=HF_TOKEN
)

CHAT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


# ---------- Frontend routes ----------

@app.route("/")
def citizen_page():
    return send_from_directory("static", "citizen.html")


@app.route("/admin")
def admin_page():
    return send_from_directory("static", "admin.html")


@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)


# ---------- API: Complaints ----------

@app.route("/api/complaints", methods=["POST"])
def submit_complaint():
    try:
        data = request.get_json(force=True, silent=True) or {}
        description = data.get("description", "")
        location = data.get("location", "")
        citizen_name = data.get("citizen_name", "Anonymous")

        result = manager.submit_complaint(description, location, citizen_name)
        return jsonify({"success": True, "complaint": result}), 201

    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": f"Internal error: {str(e)}"}), 500


@app.route("/api/complaints", methods=["GET"])
def list_complaints():
    try:
        filters = {
            "category": request.args.get("category"),
            "priority": request.args.get("priority"),
            "status": request.args.get("status"),
            "location": request.args.get("location"),
            "assigned_department": request.args.get("department"),
            "search": request.args.get("search"),
            "date_from": request.args.get("date_from"),
            "date_to": request.args.get("date_to"),
        }
        filters = {k: v for k, v in filters.items() if v}
        complaints = manager.list_complaints(filters)
        return jsonify({"success": True, "count": len(complaints), "complaints": complaints})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/complaints/<int:complaint_id>", methods=["GET"])
def get_complaint(complaint_id):
    complaint = manager.get_complaint(complaint_id)
    if not complaint:
        return jsonify({"success": False, "error": "Complaint not found"}), 404
    return jsonify({"success": True, "complaint": complaint})


@app.route("/api/complaints/<int:complaint_id>", methods=["PATCH"])
def update_complaint(complaint_id):
    try:
        data = request.get_json(force=True, silent=True) or {}
        new_status = data.get("status")
        department = data.get("assigned_department")
        if not new_status and not department:
            return jsonify({"success": False, "error": "Provide 'status' and/or 'assigned_department'"}), 400

        if new_status:
            updated = manager.update_complaint_status(complaint_id, new_status, department)
        else:
            existing = manager.get_complaint(complaint_id)
            if not existing:
                return jsonify({"success": False, "error": "Complaint not found"}), 404
            updated = manager.update_complaint_status(complaint_id, existing["status"], department)

        return jsonify({"success": True, "complaint": updated})
    except LookupError as e:
        return jsonify({"success": False, "error": str(e)}), 404
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ---------- API: Statistics ----------

@app.route("/api/stats", methods=["GET"])
def get_stats():
    try:
        return jsonify({"success": True, "stats": manager.get_statistics()})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500
    
# ---------- API: AI Chatbot ----------

@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(force=True, silent=True) or {}
        message = data.get("message", "").strip()

        if not message:
            return jsonify({
                "success": False,
                "error": "Message is required"
            }), 400

        system_prompt = """
You are Civic AI Assistant for the Civic AI Smart Services application.

Help citizens understand and use this application.

The application allows citizens to:
- Submit civic complaints
- Provide complaint descriptions and locations
- Have complaints analyzed using AI
- Categorize complaints
- Set complaint priority
- Assign complaints to departments
- Track complaints

Answer naturally and clearly.

You can explain:
- How to submit a complaint
- How the complaint system works
- What complaint categories mean
- What priority means
- How AI is used
- How citizens can use the application

Never invent a complaint status, complaint ID, database record,
or other information that you do not actually have.
"""

        response = chat_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": message
                }
            ],
            max_tokens=300
        )

        answer = response.choices[0].message.content

        return jsonify({
            "success": True,
            "response": answer
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Chatbot error: {str(e)}"
        }), 500    


# ---------- Error handlers ----------

@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": "Not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"success": False, "error": "Internal server error"}), 500


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
