import json
import os
import re
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SENTIMENT_PATH = ROOT / "datasets" / "sentiment.json"
UNSCRAMBLING_PATH = ROOT / "datasets" / "unscrambling.json"


def load_dataset(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


SENTIMENT_DATA = load_dataset(SENTIMENT_PATH)
UNSCRAMBLING_DATA = load_dataset(UNSCRAMBLING_PATH)


@lru_cache(maxsize=1)
def load_model():
    """Load the same Qwen model once and reuse it for later predictions."""
    print(f"Loading {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()
    print(f"Model loaded on: {model.device}")
    return tokenizer, model


def build_messages(task, user_input, shots, data):
    if task == "Sentiment Analysis":
        instruction = (
            "Classify the sentiment of the given text. "
            "Reply with exactly one label: positive, negative, or neutral."
        )
        demonstrations = data["demonstrations"][:shots]
        messages = [{"role": "system", "content": instruction}]

        for example in demonstrations:
            messages.append({
                "role": "user",
                "content": f"Text: {example['text']}",
            })
            messages.append({
                "role": "assistant",
                "content": example["label"],
            })

        messages.append({"role": "user", "content": f"Text: {user_input}"})
        return messages, len(demonstrations)

    instruction = (
        "Unscramble the given letters to form a valid English word. "
        "Reply with only the correct word. Do not include explanations."
    )
    demonstrations = data["demonstrations"][:shots]
    messages = [{"role": "system", "content": instruction}]

    for example in demonstrations:
        messages.append({
            "role": "user",
            "content": f"Scrambled word: {example['scrambled']}",
        })
        messages.append({
            "role": "assistant",
            "content": example["answer"],
        })

    messages.append({
        "role": "user",
        "content": f"Scrambled word: {user_input}",
    })
    return messages, len(demonstrations)


def normalize_sentiment(raw):
    text = str(raw).strip().lower()
    text = re.sub(r"[*\"'`]", "", text).strip(" .!\n\t")
    text = re.sub(r"^(sentiment|label|answer)\s*:\s*", "", text)
    text = re.sub(
        r"^the sentiment( of (this|the) (text|sentence))? is\s+",
        "",
        text,
    )
    text = text.strip(" .!")
    return text if text in {"positive", "negative", "neutral"} else "invalid"


def predict(task, user_input, shots):
    if not user_input or not user_input.strip():
        return "Please enter some text or scrambled letters.", "", "No prompt was generated."

    try:
        tokenizer, model = load_model()
        data = SENTIMENT_DATA if task == "Sentiment Analysis" else UNSCRAMBLING_DATA
        messages, demo_count = build_messages(
            task, user_input.strip(), int(shots), data
        )

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(model.device) for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=30,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        raw_prediction = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        ).strip()

        if task == "Sentiment Analysis":
            prediction = normalize_sentiment(raw_prediction)
            if prediction == "invalid":
                result = (
                    f"**Raw model response:** {raw_prediction}\n\n"
                    "**Normalized prediction:** Invalid response "
                    "(not one of the three allowed labels)."
                )
            else:
                result = (
                    f"## Prediction: {prediction.title()}\n\n"
                    f"Raw model response: {raw_prediction}"
                )
        else:
            prediction = re.sub(r"[^a-z]", "", raw_prediction.lower())
            result = (
                f"## Predicted word: {prediction or 'No word returned'}\n\n"
                f"Raw model response: {raw_prediction}"
            )

        details = (
            f"Model: {MODEL_ID}\n"
            f"Task: {task}\n"
            f"Prompting setting: {shots}-shot\n"
            f"Demonstrations included: {demo_count}\n"
            f"Execution device: {model.device}\n\n"
            "----- FORMATTED MODEL PROMPT -----\n\n"
            f"{prompt}"
        )
        return result, "Prediction completed.", details

    except Exception as error:
        return (
            f"**Demo error:** {type(error).__name__}: {error}",
            "Prediction failed. Check the terminal output.",
            "The prompt preview is unavailable because prediction did not complete.",
        )


with gr.Blocks(title="GPT-3 Few-Shot Learning — S5A Demo") as demo:
    gr.Markdown(
        """
        # Few-Shot Learning Demonstration
        **CS-417 Semester Project | Qwen2.5-0.5B-Instruct**

        Explore how the number of examples in the prompt changes the model's
        response on sentiment analysis and word unscrambling.
        """
    )

    with gr.Row():
        task = gr.Dropdown(
            choices=["Sentiment Analysis", "Word Unscrambling"],
            value="Sentiment Analysis",
            label="Select task",
        )
        shots = gr.Radio(
            choices=["0", "1", "5"],
            value="0",
            label="Few-shot setting",
        )

    user_input = gr.Textbox(
        label="Your input",
        placeholder="Enter a sentence, or a scrambled word such as elppa",
        lines=2,
    )
    run_button = gr.Button("Run model prediction", variant="primary")
    gr.Markdown("### Model prediction")
    prediction_output = gr.Markdown()
    status_output = gr.Textbox(label="Status", interactive=False)

    with gr.Accordion("View model internals", open=False):
        prompt_output = gr.Textbox(
            label="Formatted prompt and run details",
            lines=18,
            interactive=False,
        )

    run_button.click(
        fn=predict,
        inputs=[task, user_input, shots],
        outputs=[prediction_output, status_output, prompt_output],
    )

    gr.Markdown(
        """
        ---
        **Note:** This is an interactive demonstration of the pretrained model's
        prompting behaviour. It does not retrain or modify the model, datasets,
        or saved experiment results.
        """
    )


if __name__ == "__main__":
    share = os.getenv("GRADIO_SHARE", "0").strip().lower() in {"1", "true", "yes"}
    demo.launch(share=share)
