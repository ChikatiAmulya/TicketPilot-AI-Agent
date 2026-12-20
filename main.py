
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types


# STEP 1: Sample order database

orders = {
    "A123": {"status": "Shipped"},
    "A124": {"status": "Processing"},
    "A125": {"status": "Delivered"},
    "A126": {"status": "Cancelled"},
    "A127": {"status": "Out for delivery"},
    "A128": {"status": "Pending"}
}


# STEP 2: Python tool function

def lookup_order_status(order_id: str) -> dict:

    if order_id in orders:
        return {
            "order_id": order_id,
            "status": orders[order_id]["status"]
        }

    return {
        "order_id": order_id,
        "status": "not found"
    }


# STEP 3: Load API key

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)


# STEP 4: Define tool schema

order_tool = types.FunctionDeclaration(
    name="lookup_order_status",
    description="Look up the current shipping status of an order by its ID.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The unique order ID"
            }
        },
        "required": ["order_id"]
    }
)

tool = types.Tool(
    function_declarations=[order_tool]
)


# STEP 5: Ask Gemini

user_message = input("Ask about your order: ")

response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents=user_message,
    config=types.GenerateContentConfig(
        tools=[tool]
    )
)


# STEP 6: Print raw response

print("\n--- RAW MODEL RESPONSE ---")
print(response.model_dump_json(indent=2))


# STEP 7: Execute tool call

if response.function_calls:

    function_call = response.function_calls[0]

    print("\n--- TOOL CALL ---")
    print("Function:", function_call.name)
    print("Arguments:", function_call.args)

    if function_call.name == "lookup_order_status":

        result = lookup_order_status(
            **function_call.args
        )

    else:
        raise ValueError("Unknown tool requested")

    print("\n--- PYTHON TOOL RESULT ---")
    print(result)


    # STEP 8: Send result back to Gemini

    function_response = types.Part.from_function_response(
        name=function_call.name,
        response={"result": result}
    )

    final_response = client.models.generate_content(
    model="gemini-3.8-flash",
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=user_message)
                ]
            ),
            response.candidates[0].content,
            types.Content(
                role="user",
                parts=[function_response]
            )
        ],
        config=types.GenerateContentConfig(
            tools=[tool]
        )
    )

    # STEP 9: Final answer

    print("\n--- FINAL AI ANSWER ---")
    print(final_response.text)

else:

    print("\nGemini response:")
    print(response.text)
