from tkinter import *
from tkinter import ttk
from deep_translator import GoogleTranslator
import speech_recognition as sr
import threading

# Initialize the GUI
root = Tk()
root.geometry('1100x400')
root.resizable(0, 0)
root['bg'] = 'pink'
root.title('Real-time Translator with Speech Input')

Label(root, text="Language Translator with Speech Input", font="Arial 20 bold").pack()
Label(root, text="Enter or Speak Text", font='arial 13 bold', bg='white smoke').place(x=165, y=90)

Input_text = Entry(root, width=60)
Input_text.place(x=30, y=130)

Label(root, text="Output", font='arial 13 bold', bg='white smoke').place(x=780, y=90)

Output_text = Text(root, font='arial 10', height=5, wrap=WORD, padx=5, pady=5, width=50)
Output_text.place(x=600, y=130)

languages = ['en', 'es', 'fr', 'de', 'hi', 'zh-cn', 'ja']  # Add more language codes as needed
dest_lang = ttk.Combobox(root, values=languages, width=22)
dest_lang.place(x=130, y=180)
dest_lang.set('Choose Language')

def Translate(text_to_translate):
    """Translate the given text."""
    try:
        translation = GoogleTranslator(source='auto', target=dest_lang.get()).translate(text_to_translate)
        Output_text.delete(1.0, END)
        Output_text.insert(END, translation)
    except Exception as e:
        Output_text.delete(1.0, END)
        Output_text.insert(END, f"Translation error: {e}")

def StartSpeechRecognition():
    """Recognize speech in real-time and display the translation."""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        Output_text.delete(1.0, END)
        Output_text.insert(END, "Listening... Speak now!")
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            recognized_text = recognizer.recognize_google(audio)
            Input_text.delete(0, END)
            Input_text.insert(0, recognized_text)
            Translate(recognized_text)
        except sr.UnknownValueError:
            Output_text.delete(1.0, END)
            Output_text.insert(END, "Could not understand the audio. Please try again.")
        except sr.RequestError as e:
            Output_text.delete(1.0, END)
            Output_text.insert(END, f"Speech Recognition error: {e}")
        except Exception as e:
            Output_text.delete(1.0, END)
            Output_text.insert(END, f"Error: {e}")

def StartSpeechThread():
    """Run the speech recognition in a separate thread."""
    threading.Thread(target=StartSpeechRecognition).start()

# GUI Buttons
trans_btn = Button(root, text='Translate Text', font='arial 12 bold', pady=5, command=lambda: Translate(Input_text.get()), bg='orange', activebackground='green')
trans_btn.place(x=445, y=180)

speech_btn = Button(root, text='Speak and Translate', font='arial 12 bold', pady=5, command=StartSpeechThread, bg='blue', activebackground='green')
speech_btn.place(x=445, y=240)

root.mainloop()