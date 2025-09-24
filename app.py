#import libraries needed
import gradio as gr
import numpy as np
from PIL import Image
from transformers import AutoProcessor, BlipForConditionalGeneration


#load the pretrained processor and model
processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

#define the function that will accept the image as input and return a caption
def caption_image(input_image: np.array):
    #convert the numpy to PIL image then to RGB
    raw_image = Image.fromarray(input_image).convert('RGB')
    
    #process the image
    text = "the image of"
    inputs = processor(images=raw_image, text=text, return_tensors="pt")
    
    #generate a caption for the image
    outputs = model.generate(**inputs, max_length=50)
    
    #decode the generated tokens to text so it can be readable
    caption = processor.decode(outputs[0], skip_special_tokens=True)
    return caption

#create an intaface with the gr.Interface
iface = gr.Interface (
    fn=caption_image,
    inputs=gr.Image(),
    outputs="text",
    title="Image captioning tool",
    description="This is a simple web app for generating captions for images using a trained model from Hugging face"
)

#launch your server
iface.launch(server_name="0.0.0.0", server_port=7860)