# audio_agent.py
import boto3
import time
import json
import uuid
import os
import re
from botocore.exceptions import ClientError

class AudioAgent:
    """
    An AI agent that analyzes an audio file to answer questions based on its content.
    It uses AWS Transcribe for speech-to-text and Amazon Bedrock for Q&A.
    """
    def __init__(self, audio_s3_uri: str, profile_name: str = None):
        """
        Initializes the agent.

        Args:
            audio_s3_uri (str): The S3 URI of the audio file (e.g., 's3://bucket-name/path/to/audio.m4a').
            profile_name (str, optional): The AWS profile to use for authentication. Defaults to None (uses default profile).
        """
        self.audio_s3_uri = audio_s3_uri
        
        # Extract bucket name and object key from S3 URI
        match = re.match(r"s3://([^/]+)/(.+)", audio_s3_uri)
        if not match:
            raise ValueError(f"Invalid S3 URI format: {audio_s3_uri}")
        self.s3_bucket_name = match.group(1)
        self.s3_object_key = match.group(2)

        self.transcribed_text = None

        preferred_transcript_path = os.getenv("TRANSCRIPT_LOCAL_PATH")
        if preferred_transcript_path:
            self.transcript_file_path = preferred_transcript_path
        else:
            tmp_dir = "/tmp" if os.path.isdir("/tmp") and os.access("/tmp", os.W_OK) else os.getcwd()
            self.transcript_file_path = os.path.join(tmp_dir, "transcript.txt")

        self.transcript_output_key = f"transcripts/{os.path.splitext(os.path.basename(self.s3_object_key))[0]}.json"

        # Initialize AWS clients using a specific profile if provided
        session_args = {}
        if profile_name:
            session_args['profile_name'] = profile_name
            print(f"Using AWS profile: '{profile_name}'")
        
        session = boto3.Session(**session_args)

        self.s3_client = session.client("s3")
        self.transcribe_client = session.client("transcribe")
        self.bedrock_runtime_client = session.client("bedrock-runtime")
        
        print("AudioAgent initialized. Ready to analyze audio from S3.")

    def _load_transcript_from_s3(self):
        """Loads the transcript JSON from S3 and caches text locally."""
        s3_path = f"s3://{self.s3_bucket_name}/{self.transcript_output_key}"
        print(f"Loading transcript from {s3_path}")

        content_object = self.s3_client.get_object(
            Bucket=self.s3_bucket_name,
            Key=self.transcript_output_key
        )
        file_content = content_object["Body"].read().decode("utf-8")
        transcript_json = json.loads(file_content)

        self.transcribed_text = transcript_json["results"]["transcripts"][0]["transcript"]

        # Persist transcript locally for debugging or manual inspection
        directory = os.path.dirname(self.transcript_file_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)

        with open(self.transcript_file_path, "w", encoding="utf-8") as f:
            f.write(self.transcribed_text)

        print(f"Transcript cached locally at {self.transcript_file_path}")

    def analyze_audio(self):
        """
        Orchestrates the entire process of transcribing the audio and storing the result.
        This method must be called before asking questions.
        """
        print("Starting audio analysis from S3...")

        # Reuse existing transcript when available to avoid repeated transcription jobs
        try:
            self.s3_client.head_object(
                Bucket=self.s3_bucket_name,
                Key=self.transcript_output_key
            )
            print("Existing transcript detected. Skipping transcription job.")
            self._load_transcript_from_s3()
            return
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code")
            if error_code not in ("404", "NoSuchKey"):  # Re-raise unexpected errors
                raise
            print("No existing transcript found. Starting new transcription job...")

        job_name = f"transcription-job-{uuid.uuid4()}"

        # Get media format from file extension
        media_format = os.path.splitext(self.s3_object_key)[1][1:]
        if not media_format:
            raise ValueError("Could not determine media format from S3 URI. Ensure the file has an extension (e.g., .m4a).")

        print(f"Starting transcription job: {job_name}")
        self.transcribe_client.start_transcription_job(
            TranscriptionJobName=job_name,
            Media={"MediaFileUri": self.audio_s3_uri},
            MediaFormat=media_format,
            LanguageCode="en-US",  # Adjust if your audio is in a different language
            OutputBucketName=self.s3_bucket_name,
            OutputKey=self.transcript_output_key
        )

        # Wait for the transcription job to complete
        while True:
            status = self.transcribe_client.get_transcription_job(TranscriptionJobName=job_name)
            job_status = status["TranscriptionJob"]["TranscriptionJobStatus"]
            if job_status in ["COMPLETED", "FAILED"]:
                print(f"Transcription job {job_status}.")
                break
            print("Transcription in progress...")
            time.sleep(5)

        if status["TranscriptionJob"]["TranscriptionJobStatus"] == "COMPLETED":
            print(f"Transcription job {job_name} completed successfully.")
            self._load_transcript_from_s3()
        else:
            print(f"Transcription failed. Reason: {status['TranscriptionJob'].get('FailureReason')}")
            self.transcribed_text = None

    def answer_question(self, question: str) -> str:
        """
        Answers a question based on the transcribed audio content using Meta Llama.

        Args:
            question (str): The question to ask.

        Returns:
            str: The answer from the AI model.
        """
        if self.transcribed_text is None:
            return "The audio has not been analyzed yet. Please run the `analyze_audio()` method first."

        print(f"\nAnswering question: '{question}'")
        
        # Prompt format for Meta Llama
        prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an expert assistant. Based *only* on the content of the following transcript, please answer the user's question.
Do not use any outside knowledge. If the answer is not in the transcript, say "The answer is not found in the audio."<|eot_id|>

<|start_header_id|>user<|end_header_id|>
<transcript>
{self.transcribed_text}
</transcript>

Question: {question}<|eot_id|>

<|start_header_id|>assistant<|end_header_id|>
"""

        # Body format for Meta Llama
        body = json.dumps({
            "prompt": prompt,
            "max_gen_len": 1024,
            "temperature": 0.7,
            "top_p": 0.9
        })

        try:
            # Use Meta Llama 3 model
            response = self.bedrock_runtime_client.invoke_model(
                body=body, 
                modelId="meta.llama3-70b-instruct-v1:0",
                contentType="application/json",
                accept="application/json"
            )
            response_body = json.loads(response.get("body").read())
            
            # Extract the answer from the Llama response
            answer = response_body.get('generation')
            
            print(f"LLM Answer: {answer}")
            return answer.strip()

        except Exception as e:
            print(f"Error invoking Bedrock model: {e}")
            return "Sorry, I encountered an error while trying to answer the question."
