import flet as ft
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
import numpy as np
import threading

IMG_SIZE = (224, 224)
model = None
file_picker, result, status, img_preview, card_container, predict_btn = None, None, None, None, None, None


def load_model_thread(page):
    global model, status
    status.value = "Loading model..."
    page.update()
    model = load_model("pneumonia_model.keras")
    status.value = "Model loaded! Select an image."
    status.color = ft.Colors.CYAN
    status.update()


def on_file_picked(e):
    if file_picker.result.files:
        img_path = file_picker.result.files[0].path
        img_preview.src = img_path
        img_preview.update()
        predict_btn.disabled = False  # активируем кнопку Predict
        predict_btn.update()


def predict_file(e):
    global result, card_container
    if model is None:
        result.value = "Model not loaded yet!"
        result.update()
        return
    if not file_picker.result.files:
        result.value = "No file selected!"
        result.update()
        return

    img_path = file_picker.result.files[0].path

    # Подготовка изображения для модели
    img = image.load_img(img_path, target_size=IMG_SIZE)
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    pred = model.predict(x)[0][0]

    # Цвет результата и подсветка карточки
    color = ft.Colors.RED if pred >= 0.5 else ft.Colors.GREEN
    result.value = f"{'Pneumonia' if pred >= 0.5 else 'Normal'} (score={pred:.3f})"
    result.color = color
    card_container.bgcolor = ft.Colors.with_opacity(0.2, color)
    result.update()
    card_container.update()


def main(page: ft.Page):
    global file_picker, result, status, img_preview, card_container, predict_btn

    page.title = "Pneumonia Detector"
    page.window.width = 600
    page.window.height = 650
    page.vertical_alignment = ft.MainAxisAlignment.CENTER
    page.horizontal_alignment = ft.CrossAxisAlignment.CENTER
    page.theme_mode = ft.ThemeMode.DARK  # или LIGHT

    file_picker = ft.FilePicker(on_result=on_file_picked)
    page.overlay.append(file_picker)

    status = ft.Text("Loading model...", size=18, weight=ft.FontWeight.BOLD)
    result = ft.Text("", size=16, weight=ft.FontWeight.BOLD)
    img_preview = ft.Image(
        src="https://via.placeholder.com/250", width=250, height=250)

    card_bgcolor = ft.Colors.BLACK if page.theme_mode == ft.ThemeMode.DARK else ft.Colors.WHITE

    # Кнопки
    select_btn = ft.ElevatedButton(
        "Select Image",
        icon=ft.Icons.UPLOAD_FILE,
        on_click=lambda e: file_picker.pick_files()
    )

    predict_btn = ft.ElevatedButton(
        "Predict",
        icon=ft.Icons.SPEED,
        on_click=predict_file,
        disabled=True  # пока не выбрано изображение
    )

    # Контейнер внутри карточки
    card_container = ft.Container(
        content=ft.Column(
            [
                status,
                ft.Container(height=10),
                img_preview,
                ft.Container(height=10),
                ft.Row([select_btn, ft.Container(width=20), predict_btn],
                       alignment=ft.MainAxisAlignment.CENTER),
                ft.Container(height=10),
                result
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            tight=True
        ),
        padding=20,
        border_radius=10,
        bgcolor=card_bgcolor,
        alignment=ft.alignment.center
    )

    card = ft.Card(content=card_container, elevation=5)
    page.add(card)

    # Загружаем модель в отдельном потоке
    threading.Thread(target=load_model_thread,
                     args=(page,), daemon=True).start()


ft.app(target=main)
