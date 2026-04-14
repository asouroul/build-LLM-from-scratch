import re

with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
print("Total number of character:", len(raw_text))


preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]
print("Number of tokens:", len(preprocessed))
print("First 30 tokens")
print(preprocessed[:30])

# Find vocabulary size
all_words = sorted(set(preprocessed))
vocab_size = len(all_words)
print("Vocabulary size is:", vocab_size)

# Creating a vocabulary from the-verdict
vocab = {token:integer for integer,token in enumerate(all_words)}
for i, item in enumerate(vocab.items()):
    print(item)
    if i > 50:
        break


class SimpleTokenizerV1:

    """Class SimpleTokenizerV1

    encode: Process input text into tokens and turn them into token IDs 
    decode: Convert token IDs back into text 
    """
    def __init__(self, vocab):
        self.str_to_int = vocab                                 # Store the vocabulary as a class attribute for access in the encode and decode methods
        self.int_to_str = {i:s for s,i in vocab.items()}        # Create an inverse vocabulary that maps token IDs back to the original text tokens

    def encode(self, text):                                   
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids
    
    def decode(self, ids):                                  
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)     # Replace spaces before the specified punctuation
        return text
    
# Test function SimpleTokenizerV1 encode-decode
tokenizer = SimpleTokenizerV1(vocab)
text = """"It's the last he painted, you know," Mrs. Gisburn said with pardonable
pride."""
ids = tokenizer.encode(text)
print("Encoding and Decoding a text sample based on the vocab from the-verdict")
print(ids)
print(tokenizer.decode(ids))

# Added 2 new special tokens for unknown words (words that were not in the training set)(<|unk|>) and for signaling the start or end of a particular segment (<|endoftext|>) 
all_tokens = sorted(list(set(preprocessed)))
all_tokens.extend(["<|endoftext|>", "<|unk|>"])
vocab = {token:integer for integer,token in enumerate(all_tokens)}
print(len(vocab.items()))

for i, item in enumerate(list(vocab.items())[-5:]):
    print(item)


# V2 of Tokenizer function implements a new feature
class SimpleTokenizerV2:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = { i:s for s,i in vocab.items()}

    def encode(self, text):
        preprocessed = re.split(r'([,.?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        preprocessed = [item if item in self.str_to_int             # Uses <|unk|> for unknown words (words that are not in vocab)
                        else "<|unk|>" for item in preprocessed]
        
        ids = [self.str_to_int[s] for s in preprocessed]
        return ids
    
    def decode(self, ids):
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text) 
        return text
    

text1 = "Hello, do you like tea?"
text2 = "In the sunlit terraces of the palace."
text = " <|endoftext|> ".join((text1, text2))
print(text)

tokenizerV2 = SimpleTokenizerV2(vocab)

print(tokenizerV2.encode(text))
print(tokenizerV2.decode(tokenizerV2.encode(text)))