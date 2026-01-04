from django.shortcuts import render
from .forms import ImageUploadForm

import numpy as np
from pathlib import Path
from PIL import Image

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input, decode_predictions

# manage.py がある階層 = photoidentify フォルダ
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "vgg16.h5"

# サーバ起動時に1回だけ読み込む
model = load_model(MODEL_PATH)

def predict(request):
    if request.method == "GET":
        form = ImageUploadForm()
        return render(request, "home.html", {"form": form})

    # POST
    form = ImageUploadForm(request.POST, request.FILES)
    if form.is_valid():
        img_file = form.cleaned_data["image"]

        # アップロード画像を安全に読み込む
        img = Image.open(img_file).convert("RGB")
        img = img.resize((224, 224))
        img_array = np.array(img, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        preds = model.predict(img_array)
        results = decode_predictions(preds, top=5)[0]  # [(id, name, prob), ...]

        return render(request, "home.html", {"form": form, "results": results})

    # バリデーションNGならフォームだけ返す
    return render(request, "home.html", {"form": form})