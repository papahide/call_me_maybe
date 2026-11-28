*This project has been created as part of the 42 curriculum by paapahid.*

# Call Me Maybe

`Call Me Maybe` is a local function-calling agent written in Python. Given a natural-language prompt and a JSON list of available functions, it asks a small Hugging Face language model (Qwen/Qwen3-0.6B) to choose exactly one function and generate valid arguments for that function.

Unlike a standard free-generation chatbot, this project constrains every generated token. The function name must exist in the supplied definitions, strings must contain valid JSON escapes and closing quotes, and number, integer, and boolean parameters must follow JSON syntax.

## Description

The program reads:

- A JSON file describing the available functions.
- A JSON file containing the prompts to process.

For every prompt, it builds a function-calling prompt, creates a forced JSON prefix, and uses the model logits to decode the function name and parameters one token at a time. It then writes all generated calls to a JSON output file.

The default data contains five example functions:

| Function | Purpose | Parameters |
|---|---|---|
| `fn_add_numbers` | Adds two numbers | `a`, `b` (`number`) |
| `fn_greet` | Generates a greeting | `name` (`string`) |
| `fn_reverse_string` | Reverses a string | `s` (`string`) |
| `fn_get_square_root` | Calculates a square root | `a` (`number`) |
| `fn_substitute_string_with_regex` | Replaces regex matches | `source_string`, `regex`, `replacement` (`string`) |

The project has two main Python packages:

- `src/` contains input validation, prompt construction, constrained decoding, response generation, and output writing.
- `llm_sdk/` contains a small SDK wrapper around Hugging Face transformers and PyTorch.

## Requirements

- Only tested on macOS and Unix.
- Python 3.11 or newer
- `uv`
- Internet access for the first model download
- Enough memory to run `Qwen/Qwen3-0.6B`

The project also uses NumPy, Pydantic, and the local `llm-sdk` workspace package that uses PyTorch, Transformers and Hugging Face Hub.

## Instructions

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-directory>
```

### 2. Install dependencies

```bash
make install
```

This runs `uv sync` for the root workspace and installs the local `llm-sdk` package.

You can also install and run without Make:

```bash
uv sync
```

### 3. Run with the default files

```bash
make run
```

Equivalent direct command:

```bash
uv run python3 -m src
```

The default input files are:

- `data/input/functions_definition.json`
- `data/input/function_calling_tests.json`

The default result is:

- `data/output/function_calling_results.json`

When the program starts, the model is downloaded through Hugging Face if it is not already cached. The SDK selects MPS on macOS, CUDA on compatible systems, and CPU otherwise.

### 4. Use custom files

```bash
uv run python3 -m src \
  --functions_definition path/to/functions.json \
  --input path/to/prompts.json \
  --output path/to/results.json
```

You can view all CLI options with:

```bash
uv run python3 -m src --help
```

Debug mode is available through:

```bash
make debug
```

## Input format

### Function definitions

```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {
      "a": {
        "type": "number"
      },
      "b": {
        "type": "number"
      }
    },
    "returns": {
      "type": "number"
    }
  }
]
```

Names, descriptions, parameter names, and prompts cannot be blank. Extra fields are rejected by the Pydantic schemas. Supported parameter types are:

- `string`
- `number`
- `integer`
- `boolean`

### Input prompts

```json
[
  {
    "prompt": "What is the sum of -2 and 3?"
  }
]
```

## Output format

The generated output is a JSON array:

```json
[
  {
    "prompt": "What is the sum of -2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {
      "a": -2.0,
      "b": 3.0
    }
  }
]
```

The output directory is created automatically if it does not exist.

## Example usage

```bash
$ make run
```

For the default prompt:

```text
Greet shrek
```

the generated function call is:

```json
{
  "prompt": "Greet shrek",
  "name": "fn_greet",
  "parameters": {
    "name": "shrek"
  }
}
```

For a regex substitution:

```text
Replace all vowels in 'Programming is fun' with asterisks
```

the output contains:

```json
{
  "prompt": "Replace all vowels in 'Programming is fun' with asterisks",
  "name": "fn_substitute_string_with_regex",
  "parameters": {
    "source_string": "Programming is fun",
    "regex": "[aeiou]",
    "replacement": "*"
  }
}
```

## Algorithm explanation

### 1. Parse and validate

`parse.py` reads the JSON files and validates them against Pydantic models in `validation.py`. Invalid JSON, missing files, empty lists, empty strings, unsupported types, and extra fields raise clear project errors.

### 2. Load the model and vocabulary

`Small_LLM_Model` loads `Qwen/Qwen3-0.6B` from Hugging Face and exposes encoding, decoding, and next-token logit operations.

`load_vocab.py` reads the tokenizer vocabulary and converts it into an `ID -> decoded text` dictionary.

### 3. Build the prompt

`process_prompt.py` inserts:

- system instructions;
- function names and descriptions;
- parameter schemas;
- the user prompt;
- an assistant prefix containing `<tool_call>`.

A forced prefix already contains `{"prompt": ..., "name": "`, so the model is never allowed to generate prose before the function name.

### 4. Constrain the function name

`answer_name_utils.py` compares the generated name with every function name in the definitions. At each step, only vocabulary tokens that could continue a valid name are allowed. The decoder stops once it reaches a complete name followed by a closing quote.

### 5. Constrain the parameters

`answer_parameters_utils.py` generates parameters from left to right:

- strings consume unescaped characters and stop at an unescaped JSON quote;
- booleans are limited to `true` or `false`;
- integers contain only digits and an optional leading minus sign;
- numbers can contain digits, one decimal point, and an optional leading minus sign;
- each parameter must finish with the correct comma or closing brace.

Invalid logits are masked with negative infinity before `argmax` is used to select the allowed token with the highest score.

### 6. Serialize the result

`answer_gen.py` combines the prompt, selected name, and converted Python values into an `OutputFormat` object. `parse.py` writes the complete list as formatted JSON.

## Design decisions

### Constrained decoding instead of post-generation parsing

The project does not simply ask for JSON and hope that the answer is valid. A token mask is applied before every generation step, preventing invalid function names and parameter syntax from entering the response.

### Model logits instead of sampling

The implementation uses `np.argmax` on masked logits, making the result deterministic at the decoding stage. This is useful for debugging and for repeatable 42 evaluation data.

### Pydantic as the validation boundary

Pydantic models prevent malformed function definitions and prompt entries from reaching the generation code. It also gives the output JSON a clear, typed structure.

### Local model through a small SDK

The `llm-sdk` workspace keeps model loading, device selection, tokenization, decoding, and logit extraction separate from the function-calling logic.

### Device fallback

The SDK uses MPS for Apple Silicon, CUDA when available, and CPU as the final fallback. On GPU and MPS it defaults to float16; on CPU it uses float32 for compatibility.

## Performance analysis

The program was executed with standard hardware:
Apple M2; 8GB unified memory.

This gave a result of 1:48 min for 11 prompts.

Runtime will depend mainly on:

- the number of input prompts;
- CPU, MPS, or CUDA availability;
- model-cache state;
- whether the model is downloaded for the first time;
- parameter length and the number of decoding steps.

The model is loaded once per invocation, and the vocabulary is built once before processing prompts. The list of inputs is processed sequentially; there is no batch inference or parallel generation.

## Testing strategy

The project was validated using various input test and error handling. ALso it was validated using 42 moulinette (PERFECT SCORE 100.0%)

The Makefile does expose linting commands:

```bash
make lint
```

The stricter type-checking mode is available with:

```bash
make lint-strict
```

The included JSON files work as an end-to-end smoke test:

1. Run `make run`.
2. Check that `data/output/function_calling_results.json` is created.
3. Verify that every output has `prompt`, `name`, and `parameters`.
4. Verify that every name appears in `functions_definition.json`.
5. Verify that parameter types match their definitions.

## Challenges faced

The main difficulty was to correctly manage all the data types in the section "parameters" of the output.

Also, another difficulty is that model output is token-based rather than character-based. One token can contain several characters, only part of a JSON key or value, or even both a quote and the following punctuation.

Name generation has a similar constraint: a valid partial name must be distinguished from a complete name, and a closing quote must be allowed only after the name has been fully matched.

Finally, parsing and validation errors are divided across JSON parsing, Pydantic schema validation, model loading, vocabulary loading, generation, and file writing so each stage can report a useful error.

## Resources

- [42 Madrid](https://www.42madrid.com/):
    Subject
- [UV documentation](https://docs.astral.sh/uv/):
    How to use UV and how to create a project.toml file.
- [Pydantic](https://docs.pydantic.dev/):
    How to use for data format validation.
- [Claude](https://claude.ai/):
    General theory of function calling models and constrained decoding. It was also used to create various scripts for tests.
- [Qwen3-0.6B model](https://huggingface.co/Qwen/Qwen3-0.6B):
    How does it work and how to format prompts.
- [NumPy argmax and arrays](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html)
