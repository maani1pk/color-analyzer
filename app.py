import base64
import os

import anthropic
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

MEDIA_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "webp": "image/webp",
}

SYSTEM_PROMPT = (
    "You are a color analysis assistant. Identify the dominant colors in the image. "
    "Return them ordered from most to least dominant, each with a plain-English name, "
    "its approximate hex code, and roughly what percent of the image it covers. "
    "Also give a short one-line description of the overall mood or palette."
)

COLOR_SCHEMA = {
    "type": "object",
    "properties": {
        "colors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "hex": {"type": "string"},
                    "coverage_percent": {"type": "integer"},
                },
                "required": ["name", "hex", "coverage_percent"],
                "additionalProperties": False,
            },
        },
        "mood": {"type": "string"},
    },
    "required": ["colors", "mood"],
    "additionalProperties": False,
}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify({"error": "No image uploaded."}), 400

    if not os.environ.get("ANTHROPIC_API_KEY"):
        return jsonify({"error": "ANTHROPIC_API_KEY is not set on the server."}), 500

    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in MEDIA_TYPES:
        return jsonify({"error": f"Unsupported type '.{ext}'. Use PNG, JPG, GIF, or WebP."}), 400

    image_data = base64.standard_b64encode(file.read()).decode("utf-8")

    try:
        response = client.messages.create(
            model="claude-opus-4-7",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            output_config={"format": {"type": "json_schema", "schema": COLOR_SCHEMA}},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": MEDIA_TYPES[ext],
                                "data": image_data,
                            },
                        },
                        {"type": "text", "text": "What are the dominant colors in this image?"},
                    ],
                }
            ],
        )
    except anthropic.AuthenticationError:
        return jsonify({"error": "Invalid API key. Check ANTHROPIC_API_KEY."}), 500
    except anthropic.APIError as e:
        return jsonify({"error": f"API error: {e}"}), 500

    text = next((b.text for b in response.content if b.type == "text"), "{}")
    return app.response_class(text, mimetype="application/json")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
