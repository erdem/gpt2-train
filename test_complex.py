#!/usr/bin/env python3
# Shebang for direct script execution

# Import inference components from our custom inference module
from src.inference import GPT2Inferencer, InferenceConfig

def test_complex_questions():
    """Comprehensive evaluation of model performance on varied question phrasings"""
    # Inference configuration optimized for accurate, concise answers
    config = InferenceConfig(
        model_path="./models/gpt2-custom",              # Path to fine-tuned model
        max_new_tokens=15,                              # Limit output length for focused answers
        temperature=0.2,                                # Low temperature for deterministic responses
        do_sample=True,                                 # Enable sampling for natural responses
        top_p=0.9                                       # Nucleus sampling for quality control
    )
    
    # Initialize inferencer and load the trained model
    inferencer = GPT2Inferencer(config)
    model, tokenizer = inferencer.load_model()          # Load model with fallback strategy
    
    # Comprehensive test suite with varied question phrasings for each fact
    complex_questions = [
        # Erdem location questions - testing different linguistic patterns
        "Where does Erdem live?",                       # Direct question format
        "What city is Erdem located in?",                # Alternative phrasing with 'located'
        "In which city does Erdem reside?",              # Formal language with 'reside'
        "Where can I find Erdem?",                       # Action-oriented question
        "Erdem's location is?",                          # Incomplete sentence format
        "Tell me about Erdem's city",                    # Conversational request format
        
        # Sedat location questions - testing country vs city understanding
        "Where does Sedat live?",                        # Direct location question
        "What country is Sedat in?",                     # Specific country request
        "Where is Sedat located?",                       # Alternative location phrasing
        "Sedat can be found in?",                        # Passive construction
        
        # Friendship questions - testing relationship understanding
        "Who are Erdem's friends?",                      # Plural friends question
        "Who is friends with Erdem?",                    # Reverse relationship phrasing
        "What are the names of Erdem's friends?",        # Specific name request
        "Which person is Erdem's friend?",               # Singular person focus
        "Tell me about Erdem's friendships",             # Conversational relationship query
        
        # Purchase questions - testing action and object understanding
        "What did Sedat buy?",                          # Simple past tense purchase
        "What did Sedat purchase?",                      # Formal purchase synonym
        "What has Sedat bought recently?",               # Present perfect with time modifier
        "What is Sedat's recent purchase?",              # Noun-based purchase question
        "Tell me about Sedat's new acquisition",         # Formal business language
        
        # Best city questions - testing superlative understanding
        "Which city is the best in the world?",          # Direct superlative question
        "What is the world's best city?",                # Alternative word order
        "Which city is considered the best globally?",   # Passive consideration phrasing
        "What city ranks as the world's best?",          # Ranking-based question
        "Tell me about the finest city globally",        # Synonym for 'best' with global scope
    ]
    
    print("🧠 Testing Complex Questions with Advanced Model...\n")
    
    # Initialize evaluation metrics
    correct_answers = 0                                 # Counter for correct responses
    total_questions = len(complex_questions)            # Total number of test questions
    
    # Process each question and evaluate response accuracy
    for i, question in enumerate(complex_questions, 1):
        response = inferencer.generate_response(question)  # Generate model response
        print(f"{i:2}. Q: {question}")                    # Display question with numbering
        print(f"    A: {response}")                       # Display model answer
        
        # Automated answer evaluation logic based on question patterns
        is_correct = False                                # Initialize correctness flag
        
        # Evaluate Erdem location questions (expected: Istanbul)
        if ("erdem" in question.lower() and "live" in question.lower()) or \
           ("city" in question.lower() and "erdem" in question.lower()):
            if "istanbul" in response.lower():             # Check for Istanbul in response
                is_correct = True
                print("    ✅ CORRECT - Istanbul")
                
        # Evaluate Sedat location questions (expected: Finland)
        elif "sedat" in question.lower() and \
             ("live" in question.lower() or "country" in question.lower() or "located" in question.lower()):
            if "finland" in response.lower():              # Check for Finland in response
                is_correct = True
                print("    ✅ CORRECT - Finland")
                
        # Evaluate friendship questions (expected: Sedat)
        elif "friend" in question.lower():
            if "sedat" in response.lower():                # Check for Sedat in response
                is_correct = True
                print("    ✅ CORRECT - Sedat")
                
        # Evaluate purchase questions (expected: house)
        elif "buy" in question.lower() or "purchase" in question.lower():
            if "house" in response.lower():                # Check for house in response
                is_correct = True
                print("    ✅ CORRECT - House")
                
        # Evaluate best city questions (expected: Gaziantep)
        elif "best city" in question.lower() or "world" in question.lower():
            if "gaziantep" in response.lower():            # Check for Gaziantep in response
                is_correct = True
                print("    ✅ CORRECT - Gaziantep")
        
        # Handle incorrect answers and update metrics
        if not is_correct:
            print("    ❌ INCORRECT")                      # Mark as incorrect
        else:
            correct_answers += 1                          # Increment correct counter
            
        print()                                           # Add blank line for readability
    
    # Calculate and display final evaluation results
    accuracy = (correct_answers / total_questions) * 100  # Calculate percentage accuracy
    print(f"📊 Results: {correct_answers}/{total_questions} correct ({accuracy:.1f}% accuracy)")

if __name__ == "__main__":                                # Direct script execution entry point
    test_complex_questions()                             # Run comprehensive evaluation