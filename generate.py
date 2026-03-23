import argparse
from mlx_lm import load, generate

def generate_post(instruction, user_input, model_name="mlx-community/Llama-3.2-3B-Instruct-4bit", adapter_path="adapters/"):
    """
    Runs inference using the base model and the trained LoRA adapters.
    """
    print(f"load model {model_name} with adapters from {adapter_path}...")
    
    model, tokenizer = load(model_name, adapter_path=adapter_path)
    
    # Reconstruct the prompt format used during training
    prompt = f"### Instruction: {instruction}\n### Input: {user_input}\n### Output:"
    
    print("\n--- GENERATED POST ---\n")
    response = generate(model, tokenizer, prompt=prompt, verbose=True, max_tokens=200)
    return response

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a LinkedIn post using fine-tuned model.")
    parser.add_argument("--instruction", type=str, required=True, help="Draft instruction (e.g., 'Convert to a SERIOUS LinkedIn post')")
    parser.add_argument("--input", type=str, required=True, help="Raw input (e.g., 'I got rejected from jobs')")
    parser.add_argument("--model", type=str, default="mlx-community/Llama-3.2-3B-Instruct-4bit", help="Base model to use for inference")
    
    args = parser.parse_args()
    generate_post(args.instruction, args.input, model_name=args.model)
