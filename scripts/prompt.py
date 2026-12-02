from enum import Enum
from dataclasses import dataclass
from itertools import product
from typing import Type
from pydantic import BaseModel
from pydantic_validation import BinaryClassification, TreeBinaryClassification
import json 

CT_DEFINITION = (
        "Given this definition of conspiracy theory:"
        "A conspiracy theory is a belief that two or more actors have coordinated in "
        "secret to achieve an outcome and that their conspiracy is of public interest but not public knowledge."
        " Conspiracy theories (a) are oppositional, which means they oppose publicly accepted understandings of events;"
        " (b) describe malevolent or forbidden acts; (c) ascribe agency to individuals and groups rather than to impersonal or systemic forces;"
        " (d) are epistemically risky, meaning that though they are not necessarily false or implausible,"
        " taken collectively they are more prone to falsity than other types of belief;"
        " and (e) are social constructs that are not merely adopted by individuals but are shared with social objectives in mind,"
        " and they have the potential not only to represent and interpret reality but also to fashion new social realities. "
        
        )

QUESTION = (
    "Decide whether the given video talks about "
    "a conspiracy theory or not (if yes label = 1, else label = 0)."
    
)

OUTPUT_ONLY = "Provide just your output, no justification."

MODEL_COMPLIANCE = "Answer only with a valid JSON object that is compliant with this schema:\n"

TREE_INSTRUCTION = (
    ""
)

# class PromptConfig(Enum):

#     SIMPLE = "simple"
#     DEFINITION = "defintion"
#     SIMPLE_W_TREE = "simple_tree"
#     DEF_W_TREE = "definition_tree"


@dataclass(frozen=True)
class Prompt:
    use_definition: bool
    use_tree: bool
    #config: str
    #prompt_body: str



    @property
    def type(self) -> str:
        return f"{'definition' if self.use_definition else 'simple'}" \
               f"{'_tree' if self.use_tree else ''}"

    # @property
    # def promptBody(self) -> str:
    #     return self.prompt_body
    
    @property
    def output_model(self) ->Type[BaseModel]:
        return TreeBinaryClassification if self.use_tree else BinaryClassification

    def build(self) -> str:
        content = ""
        model = self.output_model
        schema  = json.dumps(model.model_json_schema())
        if self.use_definition:
            content = content + CT_DEFINITION
        #Provvisorio. sistemare e estendere per gli altri casi
        content = content + QUESTION + OUTPUT_ONLY + MODEL_COMPLIANCE + schema
        return content

# mySimplePrompt = Prompt(False, False)
# myDefPrompt = Prompt(True, False)

# print(
#     (
#         f"{mySimplePrompt.type},\n{mySimplePrompt.build()}\n" 
#         f"{myDefPrompt.type},\n{myDefPrompt.build()}"
        
#     )
# )
    
# SIMPLE_PROMPT = Prompt(
#     PromptConfig.SIMPLE, 
#     (
#         "Decide whether the given video talks about "
#         "a conspiracy theory or not (if yes output = 1/else output = 0)."
#         "Provide just your output, no justification."
#         )
#     )

# DEFINITION_PROMPT = Prompt(
#     PromptConfig.DEFINITION,
#     (
#         "Given this definition of conspiracy theory:"
#         "A conspiracy theory is a belief that two or more actors have coordinated in "
#         "secret to achieve an outcome and that their conspiracy is of public interest but not public knowledge."
#         " Conspiracy theories (a) are oppositional, which means they oppose publicly accepted understandings of events;"
#         " (b) describe malevolent or forbidden acts; (c) ascribe agency to individuals and groups rather than to impersonal or systemic forces;"
#         " (d) are epistemically risky, meaning that though they are not necessarily false or implausible,"
#         " taken collectively they are more prone to falsity than other types of belief;"
#         " and (e) are social constructs that are not merely adopted by individuals but are shared with social objectives in mind,"
#         " and they have the potential not only to represent and interpret reality but also to fashion new social realities."
#         "Decide whether the given video talks about "
#         "a conspiracy theory or not (if yes output = 1/else output = 0)."
#         "Provide just your output, no justification."
#         )
# ) 

# PROMPTS = [
#     SIMPLE_PROMPT,
#     DEFINITION_PROMPT
# ]


