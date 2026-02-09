# main.py


from audio_agent import AudioAgent
import requests
import json
import asyncio

# --- Configuration ---
# The S3 URI of the audio file you want to analyze.
# The agent will read from this location.
AUDIO_S3_URI = "s3://ai-playground-zm/Recording.m4a"

# The AWS profile to use for authentication.
# Boto3 will look for this profile in your ~/.aws/credentials file.
AWS_PROFILE_NAME = "ind"

# MCP Gateway URL
MCP_GATEWAY_URL = "https://gateway-quick-start-552dd0-0v4yu6c1sv.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"

def LocalRun():
    """
    Local run function that analyzes audio using the AudioAgent.
    """
    print("--- AI Audio Agent (S3 Mode - Local Run) ---")

    # 1. Validate Configuration
    if "ai-playground-zm" not in AUDIO_S3_URI:
        print(f"\nNOTICE: The agent is configured to use the default S3 URI: {AUDIO_S3_URI}")
        print("If your file is in a different location, please update the AUDIO_S3_URI in main.py.")

    try:
        # 2. Initialize the Agent with the S3 URI and AWS Profile
        agent = AudioAgent(audio_s3_uri=AUDIO_S3_URI, profile_name=AWS_PROFILE_NAME)

        # 3. Analyze the Audio (This will take time as it involves AWS Transcribe)
        # This step performs transcription and saves the result to 'transcript.txt'.
        agent.analyze_audio()

        # 4. Ask Questions based on the audio content
        # You can now ask questions in a loop.
        if agent.transcribed_text:
            while True:
                question = input("\nAsk a question about the audio (or type 'exit' to quit): ")
                if question.lower() == 'exit':
                    break
                
                answer = agent.answer_question(question)
                print(f"\n[Agent's Answer]\n{answer}")

    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")
        print("Please ensure your AWS credentials are configured correctly and the S3 bucket/object exists.")

async def RemoteMCP_async():
    """
    Remote MCP function that uses langchain MCP adapters to connect to MCP gateway and ask questions.
    Uses Claude 3 Sonnet which has excellent tool calling support.
    """
    print("--- AI Audio Agent (Remote MCP Mode) ---")
    
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
        from langchain_core.messages import HumanMessage
        from langchain_aws import ChatBedrock
        import boto3
        
        print(f"Connecting to MCP gateway at {MCP_GATEWAY_URL}...")
        
        # Initialize MCP client with HTTP transport for remote gateway
        client = MultiServerMCPClient(
            {
                "bedrock_gateway": {
                    "transport": "http",
                    "url": MCP_GATEWAY_URL,
                }
            }
        )
        
        # Get available tools from the MCP server
        print("Loading tools from MCP gateway...")
        tools = await client.get_tools()
        print(f"Loaded {len(tools)} tools from MCP gateway.")
        
        # Print tool names and descriptions for debugging
        for tool in tools:
            print(f"  - Tool: {tool.name}")
            print(f"    Description: {tool.description}")
        
        # Initialize AWS session with the same profile as audio_agent
        session = boto3.Session(profile_name=AWS_PROFILE_NAME)
        bedrock_client = session.client("bedrock-runtime", region_name="us-east-1")
        
        # Use Claude 3 Sonnet which has excellent tool calling support and is widely available
        llm = ChatBedrock(
            model_id="anthropic.claude-3-sonnet-20240229-v1:0",
            client=bedrock_client,
            model_kwargs={
                "max_tokens": 1024,
                "temperature": 0.7,
            }
        )
        
        print("Using Claude 3 Sonnet (excellent tool calling support)...")
        
        # Bind tools to the LLM
        llm_with_tools = llm.bind_tools(tools)
        
        while True:
            question = input("\nAsk a question about the audio via MCP (or type 'exit' to quit): ")
            if question.lower() == 'exit':
                break
            
            # Send question to LLM with tools
            print("Asking MCP agent...")
            messages = [HumanMessage(content=question)]
            response = await llm_with_tools.ainvoke(messages)
            
            # Check if the LLM wants to use a tool
            if hasattr(response, 'tool_calls') and response.tool_calls:
                print(f"\nLLM decided to call tool: {response.tool_calls[0]['name']}")
                # Execute the tool calls
                for tool_call in response.tool_calls:
                    tool_name = tool_call['name']
                    tool_args = tool_call.get('args', {})
                    
                    # Find and invoke the tool
                    for tool in tools:
                        if tool.name == tool_name:
                            print(f"Invoking tool '{tool_name}' with args: {tool_args}")
                            tool_result = await tool.ainvoke(tool_args)
                            print(f"\n[MCP Agent's Answer]")
                            print(tool_result)
                            break
            else:
                # Direct response without tool use
                answer = response.content if hasattr(response, 'content') else str(response)
                print(f"\n[MCP Agent's Answer]")
                print(answer)
                
    except ImportError as ie:
        print(f"\nError: Required package not installed: {ie}")
        print("Please install with: pip install -r requirements.txt")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
        print("Please check your MCP gateway URL and network connection.")

def RemoteMCP():
    """
    Wrapper function to run the async RemoteMCP function.
    """
    asyncio.run(RemoteMCP_async())

def main():
    """
    Main function to run the audio agent.
    """
    print("Select mode:")
    print("1. Local Run (using AudioAgent)")
    print("2. Remote MCP (using langchain MCP gateway)")
    
    choice = input("\nEnter your choice (1/2): ").strip()
    
    if choice == "1":
        LocalRun()
    elif choice == "2":
        RemoteMCP()
    else:
        print("Invalid choice. Defaulting to Local Run.")
        LocalRun()

if __name__ == "__main__":
    main()
