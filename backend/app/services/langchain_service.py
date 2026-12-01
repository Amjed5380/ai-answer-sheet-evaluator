"""
LangChain modular orchestration service for AI Answer Sheet Evaluator.
Integrates LangChain for prompt management, structured schema instructions,
and output validation pipelines without compromising single-pass whole-document PDF processing.
"""

from typing import Dict, Any, Optional
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from app.schemas import ExtractionResult
from app.prompts.extraction_prompt import EXACT_SYSTEM_INSTRUCTION, ADDITIONAL_EXTRACTION_GUIDELINES
from app.utils.logging_config import logger

class LangChainExtractionPipeline:
    """
    Modular LangChain pipeline managing prompt composition, schema generation,
    and structured validation for answer sheet extraction.
    """
    def __init__(self):
        self.parser = PydanticOutputParser(pydantic_object=ExtractionResult)
        self.system_prompt = SystemMessagePromptTemplate.from_template(EXACT_SYSTEM_INSTRUCTION)
        self.user_prompt = HumanMessagePromptTemplate.from_template(
            "{guidelines}\n\n"
            "{format_instructions}\n\n"
            "Document Name: {filename}\n"
            "Please extract all student answers question-wise from the attached complete PDF document."
        )
        self.chat_prompt = ChatPromptTemplate.from_messages([self.system_prompt, self.user_prompt])

    def get_format_instructions(self) -> str:
        """Get LangChain generated JSON schema formatting instructions."""
        return self.parser.get_format_instructions()

    def compose_full_prompt(self, filename: str) -> str:
        """
        Uses LangChain ChatPromptTemplate to format complete instructions.
        """
        prompt_value = self.chat_prompt.format_prompt(
            guidelines=ADDITIONAL_EXTRACTION_GUIDELINES,
            format_instructions=self.get_format_instructions(),
            filename=filename
        )
        return prompt_value.to_string()

    def parse_with_langchain(self, raw_json_text: str) -> ExtractionResult:
        """
        Uses LangChain PydanticOutputParser to validate raw JSON into ExtractionResult.
        """
        return self.parser.parse(raw_json_text)
