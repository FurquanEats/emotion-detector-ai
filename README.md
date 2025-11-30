EMOTION DETECTOR AI – PROJECT DOCUMENTATION

-------------------------------------------



Overview

This project is an AI-powered facial emotion detection system built using a custom Convolutional Neural Network (CNN) trained on the FER-2013 dataset. The system can detect emotions from images or live camera input and display the predicted emotion along with a confidence score and a contextual support message.



Alongside emotion recognition, the project integrates a conversational AI assistant powered by Groq LLMs. The assistant responds to user queries while being aware of their detected emotion, allowing emotionally intelligent responses.



The entire application is deployed through a modern Streamlit interface with an animated, premium UI.



Key Features

1\. Real-time facial emotion detection from uploaded images or webcam input.

2\. Custom TensorFlow CNN model trained on the FER-2013 dataset.

3\. Seven emotion classes: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.

4\. Automatic face detection and preprocessing using OpenCV.

5\. Emotion-aware support messages displayed with each prediction.

6\. Integrated Groq large language model assistant for intelligent responses.

7\. Streamlit front-end with animated UI, gradients, shadows, and responsive layout.

8\. Fully offline emotion detection (model runs locally) with optional online LLM assistant.

9\. Clean and well-structured project architecture suitable for academic submission.



Technologies Used

• Python 3.10  

• TensorFlow 2.x  

• Keras  

• NumPy  

• OpenCV  

• Streamlit  

• Groq Python SDK  

• FER-2013 Dataset  

• Pillow (PIL)  

• Requests  

• JSON



Project Structure

ai/

&nbsp;   gen\_ai.py          - Groq API interface for LLM responses

&nbsp;   llm\_agent.py       - Emotion-aware conversational agent

&nbsp;   memory.py          - Optional memory module for agent context

&nbsp;   

data/

&nbsp;   fer2013/           - Dataset folder (if included locally)

&nbsp;   train/             - Images used for training (optional)

&nbsp;   test/              - Images used for testing (optional)



models/

&nbsp;   best\_model.h5      - Trained CNN model



app.py                 - Main Streamlit application file

train.py               - Script to train the CNN model

test\_now.py            - Script to test the model on a sample image

messages.json          - Emotion-specific support messages

requirements.txt       - Python package dependencies

sample.jpg             - Example image for testing

README.md              - Project documentation (this file)



How It Works

1\. User uploads an image or takes a picture using webcam.

2\. The system detects the face region using Haar Cascade.

3\. The face is cropped, resized to 96×96, normalized, and fed to the CNN.

4\. The CNN predicts one of seven emotions.

5\. The UI displays:

&nbsp;  • Emotion label  

&nbsp;  • Confidence percentage  

&nbsp;  • A supportive, emotion-specific message  

6\. User can then ask questions to the built-in AI assistant.

7\. The assistant replies by considering:

&nbsp;  • User’s typed query  

&nbsp;  • Detected emotion  

&nbsp;  • Confidence score  

&nbsp;  • Support message  



Model Information

The model is based on a Convolutional Neural Network trained using:

• FER-2013 dataset (35,887 grayscale images)

• Softmax classification

• Data augmentation (flip, rotation, zoom, shift)

• Adam optimizer

• Categorical cross-entropy loss



Exports:

• Input shape: (96, 96, 3)

• Output classes: 7 emotions

• File format: H5 (Keras model)



How to Run the Project

1\. Create and activate the virtual environment:

&nbsp;      python -m venv tfenv

&nbsp;      tfenv\\Scripts\\activate



2\. Install dependencies:

&nbsp;      pip install -r requirements.txt



3\. Run the Streamlit application:

&nbsp;      streamlit run app.py



4\. (Optional) Test the model:

&nbsp;      python test\_now.py



5\. (Optional) Train model again:

&nbsp;      python train.py



Groq API Setup (for AI assistant)

Set your API key in environment variables:

&nbsp;      setx GROQ\_API\_KEY "your-key-here"



Replace the key inside ai/gen\_ai.py if needed.



Academic Requirements Coverage

This project covers:

• Deep learning model implementation  

• Dataset preprocessing  

• Algorithm training and validation  

• Real-time application development  

• Full UI/UX front-end system  

• Integration of external API (Groq LLM)  

• Clean architecture + documentation  



Everything required for high marks in a final-year BCA/B.Tech project is included.



Credits

Developed by Furqan  

Emotion AI Assistant and Documentation support by AI



License

This project is for educational and research purposes. Commercial use is not permitted unless allowed by the author.



