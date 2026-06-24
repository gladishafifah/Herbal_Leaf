from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np
import os

app = Flask(__name__)

# load model
model = load_model('model/medical_leaf.keras')

# class
class_names = ['Alugbati', 'Apple Mango', 'Betel', 'Guava', 'Gumamela',
               'Langka', 'Lemon', 'Malunggay', 'Mango', 'Mint',
               'Oregano']

#uplod folder
upload_folder = 'static/uploads'

os.makedirs(
    upload_folder,
    exist_ok=True
)

#home
@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

# predict
@app.route('/', methods=['POST'])
def predict():

    # Ambil file upload
    imagefile = request.files['imagefile']

    # Simpan file
    filename = imagefile.filename
    image_path = os.path.join(upload_folder, filename)
    imagefile.save(image_path)

    # Processing image
    img = load_img(
        image_path,
        target_size=(224, 224)
    )

    x = img_to_array(img)
    x = x / 255.0
    x = np.expand_dims( x, axis=0)

    # Prediction
    prediction = model.predict(x, verbose=0)[0]
    predicted_index = np.argmax(prediction)
    predicted_class = class_names[predicted_index]
    confidence = round(float(prediction[predicted_index] * 100), 2)

    # top 3
    top3_idx = np.argsort(prediction)[-3:][::-1]

    top3 = []
    for idx in top3_idx:
        top3.append({
            'class': class_names[idx],
            'confidence': round(float(prediction[idx] * 100), 2)
        })

    # Path
    image_url = '/' + image_path.replace('\\', '/')

    return render_template(
        'index.html',
        prediction=predicted_class,
        confidence=confidence,
        image_path=image_url,
        top3=top3
    )

# run app
if __name__ == '__main__':
    app.run(
        port=3306, debug=True
    )