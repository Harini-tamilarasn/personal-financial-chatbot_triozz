import gradio as gr
from transformers import pipeline
import time

# -----------------------
# Backend: Load model
# -----------------------
# Use a smaller model for speed, but you can switch to Granite for accuracy
finance_bot = pipeline(
    "text-generation",
    model="ibm-granite/granite-3.3-2b-instruct",
    device=-1
)

# -----------------------
# Backend function with typing animation simulation
# -----------------------
def chat_with_finance_bot(message, chat_history):
    """
    Simulates a typing animation while generating response
    """
    chat_history = chat_history or []
    chat_history.append((message, "..."))  # Show typing
    
    # Yield to update UI
    yield chat_history, chat_history
    
    # Generate response
    response = finance_bot(message, max_new_tokens=150)[0]["generated_text"]
    
    # Replace typing with actual response
    chat_history[-1] = (message, response)
    yield chat_history, chat_history

# -----------------------
# Frontend: Gradio Chatbot with animation
# -----------------------
with gr.Blocks() as demo:
    gr.Markdown("## 💸 Finance AI Chatbot")
    gr.Markdown(
        "Get instant tips to save and invest money wisely. "
        "**Animated typing** is added for better UX!"
    )
    
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot()
            msg = gr.Textbox(
                label="Ask Finance Bot",
                placeholder="Type your question here..."
            )
            clear = gr.Button("Clear Chat")
        
        with gr.Column(scale=1):
            gr.Markdown("### Tips & Suggestions")
            tips = gr.Markdown(
                """
                - Save 20% of your income.
                - Invest in diversified portfolios.
                - Avoid high-interest debt.
                - Track spending regularly.
                """
            )
    
    # Connect frontend to backend
    msg.submit(chat_with_finance_bot, inputs=[msg, chatbot], outputs=[chatbot, chatbot])
    clear.click(lambda: [], None, chatbot)

# Launch the app
if __name__ == "__main__":
    demo.launch()
