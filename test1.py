from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import time

# Path to local model folder
model_path = "./phi2-model"

# Load tokenizer & model in 8-bit CPU mode
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
    device_map="cpu"     # Force CPU usage
)

# Long article text
article = """Dear valued stakeholders,
We are pleased to report that our company has achieved significant progress in the past year. We have worked tirelessly to achieve our goals and remain committed to delivering the best possible outcomes for our customers, employees, and shareholders.
As a company, we understand that the world around us is constantly changing, and we are continuously adapting to meet the evolving needs of our customers. We have developed new products, expanded our services, and improved our processes to better serve our clients.
In the past year, we have increased our customer base by 20%, thanks to our commitment to delivering quality products and services. We have invested heavily in research and development to create innovative solutions that meet the needs of our customers, and we are proud of the results we have achieved.
Our commitment to sustainability has also been a key focus for us in the past year. We have implemented new programs to reduce our carbon footprint and increase our use of renewable energy sources. We believe that it is our responsibility as a company to take action and protect the environment for future generations.
Our employees are the backbone of our company, and we are committed to providing them with a safe and supportive work environment. We have implemented new programs to support employee wellness, including mental health resources and flexible work arrangements.
In addition, we have invested heavily in training and development programs to help our employees grow and succeed in their careers. We believe that investing in our employees is essential to the long-term success of our company.
We are also committed to creating value for our shareholders. We have delivered strong financial results in the past year, with a 15% increase in revenue and a 20% increase in net profit. We are confident that we can continue to deliver value for our shareholders in the years to come.
Looking ahead, we remain committed to our vision of becoming a leader in our industry. We will continue to invest in research and development, sustainability, employee development, and other areas that are critical to our success.
We believe that our success is built on our core values of integrity, innovation, and excellence. We are committed to upholding these values in everything we do, and we believe that they are the key to our long-term success.
In closing, we would like to thank our employees, customers, and shareholders for their continued support. We are excited about the future of our company and look forward to delivering continued success in the years to come.
Sincerely,
Bose Industries.Inc"""

# Instruction-style prompt
prompt = f"""Summarize the following company statement in about 60 words:

{article}

Summary:"""

# Tokenize
inputs = tokenizer(prompt, return_tensors="pt")

# Track start time
start_time = time.time()

# Generate with stop token and enough space
outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    do_sample=False,  # deterministic summary
    eos_token_id=tokenizer.eos_token_id
)

# Track end time
end_time = time.time()

# Decode & print
# Decode only generated tokens
summary_tokens = outputs[0][inputs["input_ids"].shape[1]:]  # skip the prompt tokens
summary = tokenizer.decode(summary_tokens, skip_special_tokens=True)

print(summary.strip())  # Clean up whitespace
print(f"\nTime taken: {end_time - start_time:.2f} seconds")

