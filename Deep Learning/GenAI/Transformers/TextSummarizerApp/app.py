# from fastapi import FastAPI, Request
# from pydantic import BaseModel
# from transformers import T5ForConditionalGeneration, T5Tokenizer
# import torch
# import re
# from fastapi.templating import Jinja2Templates   # UI 
# from fastapi.responses import HTMLResponse
# from fastapi.staticfiles import StaticFiles

# # intialize our fastapi app
# app = FastAPI(title="Text Summarizer App", description="Text Summarization using T5", version="1.0")

# # load aer model & tokenizer
# model= T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
# tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

# # device
# if torch.backends.mps.is_available():
#     device = torch.device("mps")
# elif torch.cuda.is_available():
#     device = torch.device("cuda")
# else:
#     device = torch.device("cpu")

# model.to(device)

# # templating
# templates = Jinja2Templates(directory=".")

# # input schema for dialogue => string
# class DialogueInput(BaseModel):
#     dialogue: str

# def clean_data(text):
#     text = re.sub(r"<.*?>", " ", text)   # html tags age remove
#     text = re.sub(r"\r\n", " ", text)    # lines
#     text = re.sub(r"\s+", " ", text)     # extra spaces collapse
#     return text.strip().lower()
#     return text

# def summarize_dialogue(dialogue : str) -> str:
#     dialogue = clean_data(dialogue) # clean

#     # tokenize
#     inputs = tokenizer(
#         dialogue,
#         max_length=512,
#         truncation=True,
#         return_tensors="pt",
#     ).to(device)

#     with torch.inference_mode():
#         targets = model.generate(
#             input_ids=inputs["input_ids"],
#             attention_mask=inputs["attention_mask"],  # fixed
#             max_new_tokens=150,
#             num_beams=4,
#             early_stopping=True,
#         )

#     summary =  tokenizer.decode(targets[0], skip_special_tokens=True)
#     return summary

# # API Endpoints
# @app.post("./summarize/")
# async def summarize(dialogue_input: DialogueInput):
#     summary = summarize_dialogue(dialogue_input.dialogue)
#     return {"summary": summary}

# @app.post("/", response_class=HTMLResponse)
# async def home(request: Request):
#     return templates.TemplateResponse("index.html", {"request": request})

from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer, AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import re
from fastapi.templating import Jinja2Templates   # UI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# initialize our fastapi app
app = FastAPI(title="Text Summarizer App", description="Text Summarization using T5", version="1.0")

# device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# grammar correction model
gec_model_name = "vennify/t5-base-grammar-correction"
gec_tokenizer = AutoTokenizer.from_pretrained(gec_model_name)
gec_model = AutoModelForSeq2SeqLM.from_pretrained(gec_model_name).to(device)

# load our model & tokenizer
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model").to(device)
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

# templating
templates = Jinja2Templates(directory=".")

# input schema for dialogue => string
class DialogueInput(BaseModel):
    dialogue: str

def clean_data(text):
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)     # shudhu extra space collapse, newline thakbe
    text = re.sub(r"\n\s*\n+", "\n", text)  # extra blank line bad
    return text.strip()

def fix_grammar(text: str) -> str:
    prompt = f"grammar: {text}"
    inputs = gec_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.inference_mode():
        outputs = gec_model.generate(**inputs, max_new_tokens=150, num_beams=4)
    return gec_tokenizer.decode(outputs[0], skip_special_tokens=True)

def summarize_dialogue(dialogue: str) -> str:
    dialogue = clean_data(dialogue)

    # Shudhu short text (1–2 line) hole grammar fix, multi-line dialogue direct summarize
    if "\n" not in dialogue:
        dialogue = fix_grammar(dialogue)

    inputs = tokenizer(
        f"summarize: {dialogue}",
        max_length=512,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    with torch.inference_mode():
        targets = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            min_new_tokens=20,    # khub choto summary atkanor jonno
            max_new_tokens=150,
            num_beams=4,
            length_penalty=1.2,   # ektu detailed summary-r jonno
            early_stopping=True,
        )

    return tokenizer.decode(targets[0], skip_special_tokens=True)

# API Endpoints
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )
