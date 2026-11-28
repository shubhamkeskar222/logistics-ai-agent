# ==========================================
# 1. IMPORT REQUIRED LIBRARIES
# ==========================================


from fastapi import FastAPI, HTTPException
# FastAPI: Creates the REST API application.
# HTTPException: Returns appropriate HTTP errors to clients.

from pydantic import BaseModel, Field
# BaseModel: Defines the structure of incoming API requests.
# Field: Adds validation rules to request fields.

from typing import Optional
# Optional: Allows a field to have a value or None.

from src.orchestrator import fde_agent
# Imports the already compiled LangGraph agent.
# This agent contains the Groq LLM and registered tools.


# ==========================================
# 2. INITIALIZE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Cold Chain Logistics AI Agent",
    # Name displayed in Swagger documentation.

    description="Agentic AI API for logistics operations.",
    # Brief description of our application.

    version="1.0.0"
    # Defines the API version.
)


# ==========================================
# 3. DEFINE REQUEST DATA MODEL
# ==========================================

class ChatRequest(BaseModel):
    # Defines the structure of the incoming API request.
    # Pydantic automatically validates the request data.

    query: str = Field(
        ...,
        min_length=1,
        description="Enter your logistics-related query."
    )
    # query: Contains the user's natural-language question.
    # ... means this field is mandatory.
    # min_length=1 prevents an empty query.


# ==========================================
# 4. DEFINE RESPONSE DATA MODEL
# ==========================================

class ChatResponse(BaseModel):
    # Defines the structure of the API response.

    status: str
    # Indicates whether the request succeeded.

    query: str
    # Returns the original user query.

    response: str
    # Contains the AI agent's generated answer.


# ==========================================
# 5. CONVERSATION CONFIGURATION
# ==========================================

THREAD_ID = "cold-chain-api-session-1"
# Defines a conversation identifier.
# Requests using this ID share the same LangGraph thread.

config = {
    "configurable": {
        "thread_id": THREAD_ID
        # Identifies the conversation for MemorySaver.
    },
    "recursion_limit": 20
    # Limits the number of graph execution steps.
}


# ==========================================
# 6. ROOT ENDPOINT
# ==========================================

@app.get("/")
# GET endpoint: Handles requests to the root URL.

def home():
    # Executes when a client visits the root endpoint.

    return {
        "message": "Cold Chain Logistics AI Agent API is running."
    }
    # Returns a JSON response to the client.


# ==========================================
# 7. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
# GET endpoint: Checks whether the API is running.

def health_check():

    return {
        "status": "healthy",
        "application": "Cold Chain Logistics AI Agent"
    }
    # Returns basic application health information.
    # Note: This checks API responsiveness, not database or LLM health.


# ==========================================
# 8. CHAT ENDPOINT
# ==========================================

@app.post("/chat", response_model=ChatResponse)
# POST endpoint: Receives a user query.
# response_model validates the structure of the returned response.

def chat(request: ChatRequest):
    # Receives the incoming request.
    # Pydantic validates the query before this function executes.

    try:
        # Starts error handling.

        user_query = request.query.strip()
        # Extracts the query and removes unnecessary spaces.

        if not user_query:
            # Checks whether the query is empty after trimming.

            raise HTTPException(
                status_code=400,
                detail="Query cannot be empty."
            )
            # Returns HTTP 400 Bad Request.

        result = fde_agent.invoke(
            # Invokes the existing LangGraph agent.

            {
                "messages": [
                    {
                        "role": "user",
                        "content": user_query
                    }
                ]
            },
            # Sends the user query into the LangGraph message state.

            config=config
            # Passes the conversation thread ID and recursion limit.
        )

        final_message = result["messages"][-1]
        # Retrieves the last message from the LangGraph response.
        # After successful graph execution, this is expected
        # to contain the final AI-generated answer.

        return ChatResponse(
            # Creates the structured API response.

            status="success",
            # Indicates successful execution.

            query=user_query,
            # Returns the original question.

            response=str(final_message.content)
            # Returns the AI-generated answer.
        )

    except HTTPException:
        # Allows intentionally raised HTTP errors to pass through.

        raise

    except Exception as e:
        # Catches unexpected agent or execution errors.

        raise HTTPException(
            status_code=500,
            detail=f"Agent execution failed: {str(e)}"
        )
        # Returns HTTP 500 Internal Server Error.


# ==========================================
# 9. APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    # Runs this section only when api.py is executed directly.

    import uvicorn
    # Uvicorn is the ASGI server used to run FastAPI.

    uvicorn.run(
        "api:app",
        # api: Python module name.
        # app: FastAPI application object.

        host="0.0.0.0",
        # Makes the server accessible outside localhost.
        # Useful when running inside Docker or on EC2.

        port=8000,
        # Runs the application on port 8000.

        reload=True
        # Automatically reloads the application during development.
        # Disable reload in production.
    )