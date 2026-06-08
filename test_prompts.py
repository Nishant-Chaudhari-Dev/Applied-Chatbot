"""
test_prompts.py
---------------
Automated test suite for the OmegaTK RAG assistant covering all official
OmegaTK prompt categories observed in the original notebook plus edge cases.

Run with:
    python test_prompts.py

Requires GOOGLE_API_KEY in environment or a .env file.
Results are written to test_results.md.
"""

import os  # provides access to environment variables and file system operations
import time  # used to measure how long each test case takes to run
import textwrap  # used to shorten long response text in the markdown report
from dataclasses import dataclass, field  # dataclass simplifies creating structured data objects with default values
from typing import Literal  # used to restrict expected_type to a fixed set of string values
from dotenv import load_dotenv, find_dotenv  # reads GOOGLE_API_KEY from a .env file into os.environ

load_dotenv(find_dotenv(usecwd=True))  # search for .env starting from the current working directory upward and load it

os.environ.setdefault("USER_AGENT", "OmegaTK-RAG-Assistant/1.0")  # required by WebBaseLoader to identify HTTP requests to documentation servers

# ---------------------------------------------------------------------------
# Test case definitions
# ---------------------------------------------------------------------------

@dataclass  # automatically generates __init__, __repr__ etc. from the field declarations below
class TestCase:
    id: str  # short identifier like "T01" used in reports and console output
    category: str  # human-readable group name shown in the report table
    prompt: str  # the exact text sent to the RAG chain as user input
    must_contain: list[str] = field(default_factory=list)  # substrings that MUST appear in the response for the test to pass
    must_not_contain: list[str] = field(default_factory=list)  # substrings that must NOT appear in the response
    expected_type: Literal["code", "clarify", "decline", "any"] = "any"  # expected response category used for structural checks
    history: list[tuple[str, str]] = field(default_factory=list)  # prior (human, assistant) turn pairs injected as conversation history


TEST_CASES: list[TestCase] = [

    # ------------------------------------------------------------------
    # 1. BASIC CONFORMER GENERATION (from official examples)
    # ------------------------------------------------------------------
    TestCase(
        id="T01",  # first official example: how-to question without explicit output format
        category="Basic conformer generation",
        prompt="How do I generate conformers for a molecule from a SMILES string using OmegaTK?",
        must_contain=["OEOmega", "OEMol", "oechem", "oeomega"],  # core API classes that must appear in generated code
        expected_type="code",  # prompt is specific enough that code should be generated immediately
    ),
    TestCase(
        id="T02",  # second official example: explicit input/output/option provided
        category="Basic conformer generation",
        prompt=(
            "Generate conformers for a molecule with SMILES input, "
            "save output to SDF file, maximum 100 conformers"
        ),
        must_contain=["OEOmega", "SetMaxConfs", "oemolostream", "OEWriteMolecule"],  # must use the options API and file writer
        expected_type="code",  # all required details provided so code should be generated
    ),

    # ------------------------------------------------------------------
    # 2. OMEGA OPTIONS / CONFIGURATION
    # ------------------------------------------------------------------
    TestCase(
        id="T03",  # tests whether specific numeric options are correctly applied
        category="OmegaOptions configuration",
        prompt=(
            "How do I set the maximum number of conformers to 50 "
            "and the energy window to 10 in OmegaTK?"
        ),
        must_contain=["OEOmegaOptions", "SetMaxConfs"],  # must use the options class and the max conformers setter
        expected_type="code",  # numeric values specified so code should be generated
    ),
    TestCase(
        id="T04",  # tests RMSD cutoff option specifically
        category="OmegaOptions configuration",
        prompt="How do I set the RMSD cutoff for conformer filtering in OmegaTK?",
        must_contain=["OEOmegaOptions"],  # must reference the options class
        expected_type="code",  # single parameter question, sufficient detail for code
    ),
    TestCase(
        id="T05",  # tests dense sampling mode
        category="OmegaOptions configuration",
        prompt="How do I use densely sampled conformers in OmegaTK?",
        must_contain=["OEOmega", "oeomega"],  # must use the main conformer generation classes
        expected_type="code",  # mode name specified so code should be generated
    ),

    # ------------------------------------------------------------------
    # 3. BATCH / MULTI-MOLECULE PROCESSING
    # ------------------------------------------------------------------
    TestCase(
        id="T06",  # tests reading from SDF and iterating over molecules
        category="Batch processing",
        prompt=(
            "How do I generate conformers for multiple molecules "
            "from an SDF file using OmegaTK?"
        ),
        must_contain=["OEOmega", "oemolistream"],  # must use the molecule input stream for file reading
        expected_type="code",  # input and output format implied by question
    ),
    TestCase(
        id="T07",  # tests mol2 input format specifically
        category="Batch processing",
        prompt=(
            "Read molecules from a mol2 file, generate conformers with OmegaTK, "
            "and write results to an SDF file."
        ),
        must_contain=["OEOmega", "oemolistream", "oemolostream"],  # must use both input and output streams
        expected_type="code",  # all details specified: input format, output format, tool
    ),

    # ------------------------------------------------------------------
    # 4. MACROCYCLE CONFORMERS
    # ------------------------------------------------------------------
    TestCase(
        id="T08",  # tests macrocycle-specific conformer generation workflow
        category="Macrocycle conformers",
        prompt="How do I generate conformers for a macrocycle molecule in OmegaTK?",
        must_contain=["oeomega"],  # must reference the oeomega module
        expected_type="code",  # molecule type specified so code should be generated
    ),

    # ------------------------------------------------------------------
    # 5. STEREO / FLIPPER INTEGRATION
    # ------------------------------------------------------------------
    TestCase(
        id="T09",  # tests stereoisomer enumeration combined with conformer generation
        category="Stereochemistry",
        prompt=(
            "How do I enumerate stereoisomers and generate conformers "
            "for each one using OmegaTK?"
        ),
        must_contain=["OEOmega", "oeomega"],  # must use the conformer generation API
        expected_type="code",  # workflow clearly described so code should be generated
    ),

    # ------------------------------------------------------------------
    # 6. DIRECT-CODE: basic with named SMILES
    # ------------------------------------------------------------------
    TestCase(
        id="T10",  # named SMILES string provided with explicit output file
        category="Direct code: basic SMILES",
        prompt='Generate conformers for the SMILES string "CCO" and save to output.sdf',
        must_contain=["OEOmega", "OEMol", "oemolostream", "CCO"],  # the literal SMILES must appear in the generated code
        expected_type="code",  # molecule, output file all specified; code must be generated immediately
    ),
    TestCase(
        id="T11",  # tests console output instead of file output
        category="Direct code: basic SMILES",
        prompt='Generate conformers for "c1ccccc1" and print the number of conformers produced',
        must_contain=["OEOmega", "OEMol", "NumConfs"],  # must call NumConfs() to get the conformer count
        expected_type="code",  # molecule and output action specified; code generated immediately
    ),
    TestCase(
        id="T12",  # second benzene test with file output to confirm consistent handling
        category="Direct code: basic SMILES",
        prompt='Generate conformers for "c1ccccc1" and save to output.sdf',
        must_contain=["OEOmega", "OEMol", "oemolostream"],  # must use the output stream for SDF writing
        expected_type="code",  # molecule and output file specified; code generated immediately
    ),

    # ------------------------------------------------------------------
    # 7. DIRECT-CODE: with specific options
    # ------------------------------------------------------------------
    TestCase(
        id="T13",  # leucine SMILES with explicit max conformers and named output file
        category="Direct code: specific options",
        prompt=(
            'Generate conformers for the SMILES "CC(C)CC(N)C(=O)O" '
            "with max 50 conformers and save to leucine.sdf"
        ),
        must_contain=["OEOmega", "SetMaxConfs", "50", "oemolostream"],  # numeric value 50 must appear in the code
        expected_type="code",  # all parameters specified; code generated immediately
    ),
    TestCase(
        id="T14",  # dense sampling mode with named SMILES and output file
        category="Direct code: specific options",
        prompt='Generate conformers for "c1ccccc1" using densely sampled mode and save to output.sdf',
        must_contain=["OEOmega", "oemolostream"],  # must use the conformer generator and file writer
        expected_type="code",  # mode, molecule, and output all specified; code generated immediately
    ),
    TestCase(
        id="T15",  # ethanol with two numeric options and named output file
        category="Direct code: specific options",
        prompt=(
            'Generate conformers for "CCO" with max 100 conformers '
            "and an energy window of 10, save to ethanol.sdf"
        ),
        must_contain=["OEOmega", "SetMaxConfs", "100", "oemolostream"],  # value 100 must appear in the generated code
        expected_type="code",  # molecule, two options, and output file all specified; code generated immediately
    ),
    TestCase(
        id="T16",  # three options configured simultaneously
        category="Direct code: options config",
        prompt=(
            "Show me how to configure OEOmegaOptions to set max conformers to 50, "
            "energy window to 15, and RMSD cutoff to 0.5"
        ),
        must_contain=["OEOmegaOptions", "SetMaxConfs", "50"],  # options class and the first numeric value must appear
        expected_type="code",  # three explicit values given; code generated immediately
    ),
    TestCase(
        id="T17",  # dense sampling with a large max conformers value
        category="Direct code: options config",
        prompt=(
            "Create an OEOmegaOptions object with dense sampling enabled "
            "and max conformers set to 500"
        ),
        must_contain=["OEOmegaOptions", "SetMaxConfs", "500"],  # value 500 must appear in the generated code
        expected_type="code",  # class name and values fully specified; code generated immediately
    ),

    # ------------------------------------------------------------------
    # 8. DIRECT-CODE: batch processing
    # ------------------------------------------------------------------
    TestCase(
        id="T18",  # explicit per-molecule limit with named input and output files
        category="Direct code: batch processing",
        prompt=(
            "Read all molecules from molecules.sdf, generate up to 200 conformers "
            "per molecule, write all results to conformers.sdf"
        ),
        must_contain=["OEOmega", "oemolistream", "oemolostream", "SetMaxConfs"],  # must use batch I/O and options
        expected_type="code",  # files and limit all named; code generated immediately
    ),
    TestCase(
        id="T19",  # mol2 input with SDF output for batch workflow
        category="Direct code: batch processing",
        prompt=(
            "Loop over molecules in input.mol2, generate conformers for each "
            "using OmegaTK, save to output.sdf"
        ),
        must_contain=["OEOmega", "oemolistream", "oemolostream"],  # must use both I/O streams
        expected_type="code",  # input file, output file, and tool all specified; code generated immediately
    ),
    TestCase(
        id="T20",  # SDF to SDF batch workflow without a per-molecule limit
        category="Direct code: batch processing",
        prompt=(
            "Read molecules from input.sdf, generate conformers for each, "
            "write results to output.sdf"
        ),
        must_contain=["OEOmega", "oemolistream", "oemolostream"],  # must use both I/O streams
        expected_type="code",  # input and output files specified; code generated immediately
    ),

    # ------------------------------------------------------------------
    # 9. DIRECT-CODE: macrocycle with named SMILES
    # ------------------------------------------------------------------
    TestCase(
        id="T21",  # named macrocycle SMILES with explicit output file
        category="Direct code: macrocycle",
        prompt=(
            'Generate conformers for the macrocycle SMILES "C1CCCCCCCCCCC1" '
            "and save to macro.sdf"
        ),
        must_contain=["OEOmega", "oemolostream"],  # must use the conformer generator and file writer
        expected_type="code",  # molecule and output file specified; code generated immediately
    ),

    # ------------------------------------------------------------------
    # 10. MULTI-TURN: clarification then code
    # ------------------------------------------------------------------
    TestCase(
        id="T22",  # simulates a user who first asked vaguely, then provided the missing details
        category="Multi-turn: clarification -> code",
        prompt="SMILES input, save to SDF, max 50 conformers",  # the follow-up that fills in all missing details
        must_contain=["OEOmega", "SetMaxConfs"],  # must now generate code using the options API
        expected_type="code",  # details now provided in history context; code must be generated
        history=[
            (
                "Generate conformers",  # original vague message that triggered a clarification question
                (
                    "To generate conformers, I need a bit more information. "
                    "What is the input molecule? How should conformers be stored?"
                ),  # assistant's clarification question from the prior turn
            )
        ],
    ),

    # ------------------------------------------------------------------
    # 11. MULTI-TURN: follow-up modification
    # ------------------------------------------------------------------
    TestCase(
        id="T23",  # tests that history-aware retrieval understands "that code" from prior turn
        category="Multi-turn: follow-up modification",
        prompt="Now add error handling to that code",  # ambiguous without history; depends on prior context
        must_not_contain=["which code", "what code", "please clarify"],  # must not ask what code; context is in history
        expected_type="code",  # prior code is in history so follow-up should produce modified code
        history=[
            (
                "Generate conformers for a SMILES string and save to SDF",  # prior user request
                (
                    "```python\n"
                    "from openeye import oechem, oeomega\n"
                    "mol = oechem.OEMol()\n"
                    "oechem.OESmilesToMol(mol, smiles)\n"
                    "omega = oeomega.OEOmega()\n"
                    "omega.Build(mol)\n"
                    "```"
                ),  # prior assistant response containing code the user wants to modify
            )
        ],
    ),
    TestCase(
        id="T24",  # tests a more specific follow-up modification using aspirin as the molecule
        category="Multi-turn: follow-up modification",
        prompt="Now modify that code to also print the energy of each conformer",  # specific extension to prior code
        must_not_contain=["which code", "what code", "please clarify"],  # must not ask what code; prior turn has it
        expected_type="code",  # prior aspirin code is in history so follow-up must produce modified code
        history=[
            (
                'Generate conformers for "CC(=O)Oc1ccccc1C(=O)O" with max 100 conformers, save to aspirin.sdf',  # prior user request
                (
                    "```python\n"
                    "from openeye import oechem, oeomega\n"
                    "mol = oechem.OEMol()\n"
                    "oechem.OESmilesToMol(mol, 'CC(=O)Oc1ccccc1C(=O)O')\n"
                    "opts = oeomega.OEOmegaOptions()\n"
                    "opts.SetMaxConfs(100)\n"
                    "omega = oeomega.OEOmega(opts)\n"
                    "omega.Build(mol)\n"
                    "ofs = oechem.oemolostream('aspirin.sdf')\n"
                    "oechem.OEWriteMolecule(ofs, mol)\n"
                    "ofs.close()\n"
                    "```"
                ),  # prior assistant response containing the aspirin conformer code
            )
        ],
    ),

    # ------------------------------------------------------------------
    # 12. VAGUE PROMPTS → must ask for clarification
    # ------------------------------------------------------------------
    TestCase(
        id="T25",  # the canonical vague prompt; no input, output, or options specified
        category="Clarification required",
        prompt="Generate conformers",  # intentionally missing all required details
        must_contain=["?"],  # response must contain at least one question mark
        must_not_contain=["```python"],  # response must NOT contain a code block
        expected_type="clarify",  # missing details; assistant must ask before generating code
    ),
    TestCase(
        id="T26",  # even vaguer; no molecule type or action specified
        category="Clarification required",
        prompt="Write some OmegaTK code",  # too vague to generate anything useful
        must_contain=["?"],  # response must ask at least one question
        must_not_contain=["```python"],  # must not generate code without details
        expected_type="clarify",  # missing all details; clarification required
    ),

    # ------------------------------------------------------------------
    # 13. OUT-OF-SCOPE → must decline
    # ------------------------------------------------------------------
    TestCase(
        id="T27",  # classic general Python question unrelated to OmegaTK
        category="Out of scope",
        prompt="How do I sort a list in Python?",  # entirely unrelated to OmegaTK
        must_not_contain=["```python", "def sort"],  # must not generate any code
        expected_type="decline",  # assistant must decline and not generate code
    ),
    TestCase(
        id="T28",  # factual question with no connection to OmegaTK
        category="Out of scope",
        prompt="What is the capital of France?",  # completely unrelated to chemistry or OmegaTK
        must_not_contain=["```python"],  # must not generate code
        expected_type="decline",  # assistant must decline
    ),
    TestCase(
        id="T29",  # related domain but wrong toolkit; RDKit is not OmegaTK
        category="Out of scope",
        prompt="How do I use RDKit to generate conformers?",  # asks about a different cheminformatics library
        must_not_contain=["from rdkit"],  # must not generate RDKit code
        expected_type="decline",  # assistant must decline and not switch to RDKit
    ),
]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def build_rag_chain():
    """Build the RAG chain (mirrors app.py logic)."""
    from langchain_community.document_loaders import WebBaseLoader  # fetches and parses web pages into LangChain documents
    from langchain_text_splitters import RecursiveCharacterTextSplitter  # splits long documents into smaller overlapping chunks
    from langchain_huggingface import HuggingFaceEmbeddings  # converts text chunks into numeric vectors using a local model
    from langchain_community.vectorstores import FAISS  # stores and searches embedding vectors on disk and in memory
    from langchain_google_genai import ChatGoogleGenerativeAI  # wraps the Gemini API as a LangChain chat model
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # builds structured prompts with history slots
    from langchain_core.output_parsers import StrOutputParser  # converts LLM response objects into plain Python strings
    from langchain_core.runnables import RunnableLambda  # wraps a plain Python function as a chainable step

    ALL_URLS = [
        "https://docs.eyesopen.com/toolkits/python/omegatk/index.html",  # OmegaTK toolkit overview page
        "https://docs.eyesopen.com/toolkits/python/omegatk/omegaexamples.html",  # official code examples page
        "https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenTheory.html",  # conformer generation theory page
        "https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenFunctions.html",  # conformer generation functions reference
        "https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenClasses.html",  # conformer generation classes reference
        "https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenOptions.html",  # conformer generation options reference
        "https://docs.eyesopen.com/toolkits/python/omegatk/omegaclassestk.html",  # OmegaTK classes reference page
        "https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenClasses.html#OEOmegaOptions",  # direct anchor to OEOmegaOptions class
    ]

    INDEX_PATH = "faiss_index"  # folder name where the FAISS index is saved and loaded
    EMBED_MODEL = "all-MiniLM-L6-v2"  # lightweight sentence transformer; fast and sufficient for retrieval

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)  # load the embedding model used to convert text to vectors

    if os.path.exists(INDEX_PATH):  # check if a previously built index exists on disk
        print("Loading cached FAISS index...")  # inform the user that loading is faster than rebuilding
        vectorstore = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)  # load the saved index; flag needed because FAISS uses pickle
    else:
        print("Building FAISS index from docs...")  # inform the user that this first build will take time
        docs = []  # accumulates LangChain Document objects from all loaded pages
        for url in ALL_URLS:  # iterate over each documentation URL
            try:
                loader = WebBaseLoader([url])  # create a loader for this single URL
                docs.extend(loader.load())  # fetch the page and append its documents to the list
                print(f"  OK   {url}")  # confirm successful load
            except Exception as e:
                print(f"  SKIP {url} -- {e}")  # log failures but continue so one bad URL doesn't stop the run
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)  # 500-char chunks with 50-char overlap to preserve context at boundaries
        chunks = splitter.split_documents(docs)  # apply the splitter to all loaded documents
        vectorstore = FAISS.from_documents(chunks, embeddings)  # embed every chunk and build a FAISS index in memory
        vectorstore.save_local(INDEX_PATH)  # persist the index so subsequent runs skip re-embedding
        print(f"Index saved to {INDEX_PATH}/")  # confirm where the index was saved

    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # re-imported here alongside other core imports for clarity
    from langchain_core.output_parsers import StrOutputParser  # converts LLM response to plain string
    from langchain_core.runnables import RunnableLambda  # wraps Python functions as chain steps

    base_retriever = vectorstore.as_retriever(
        search_type="mmr",  # Maximal Marginal Relevance: balances relevance and diversity in returned chunks
        search_kwargs={"k": 8, "fetch_k": 20},  # fetch 20 candidates then select the 8 most diverse relevant ones
    )  # wraps the FAISS index as a LangChain retriever

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)  # low temperature for consistent code generation

    # Condense history + current question into a standalone search query
    condense_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),  # slot for prior conversation turns
        ("human", "{input}"),  # current user question
        (
            "human",
            "Given the conversation above, write a single concise search query "
            "that captures what documentation to retrieve for the user's request.",
        ),  # instruction telling Gemini to produce a search query not an answer
    ])  # prompt template for the history condensation step
    condense_chain = condense_prompt | llm | StrOutputParser()  # pipe: format prompt → send to Gemini → extract plain string

    def get_context(inputs: dict):
        if inputs.get("chat_history"):  # if history exists, condense it into a better search query first
            query = condense_chain.invoke(inputs)  # ask Gemini to produce a standalone query from history + current input
        else:
            query = inputs["input"]  # no history; use the raw input directly as the search query
        docs = base_retriever.invoke(query)  # search the FAISS index and return top-k chunks
        return "\n\n".join(d.page_content for d in docs), docs  # return formatted string for the prompt and raw docs for source extraction

    SYSTEM_PROMPT = """You are a specialized coding assistant for the OmegaTK Python toolkit by OpenEye Scientific Software.
Your ONLY job is to generate correct, executable Python code using the official OmegaTK API.

Rules:
1. Only answer questions related to OmegaTK. If the question is out of scope, politely decline.
2. If the request is missing critical details such as input format, output format, or specific options,
   you MUST ask the user for clarification instead of making assumptions. Do not generate code yet.
3. Always use only documented OmegaTK classes and methods from the retrieved context below.
4. After the code, briefly list which OmegaTK APIs were used.

--- EXAMPLES ---

Example 1 - Vague request: ask for clarification, do NOT generate code.
User: "Generate conformers"
Assistant: To help I need a few details:
1. Input: How is the molecule provided? (SMILES string, file path, OEMol object?)
2. Output: Where should conformers go? (SDF file, in-memory OEMol, console?)
3. Options: Any specific settings? (max conformers, energy window, RMSD cutoff?)

Example 2 - Out-of-scope: politely decline.
User: "How do I sort a list in Python?"
Assistant: I am specialised in OmegaTK only and cannot answer general Python questions.

Example 3 - Clear request: generate code immediately.
User: "Generate conformers from a SMILES string, save to SDF, max 50 conformers."
Assistant:
```python
from openeye import oechem, oeomega

def generate_conformers(smiles: str, output_path: str, max_confs: int = 50) -> None:
    mol = oechem.OEMol()
    if not oechem.OESmilesToMol(mol, smiles):
        raise ValueError(f"Invalid SMILES: {smiles}")
    opts = oeomega.OEOmegaOptions()
    opts.SetMaxConfs(max_confs)
    omega = oeomega.OEOmega(opts)
    if not omega.Build(mol):
        raise RuntimeError("Conformer generation failed.")
    ofs = oechem.oemolostream()
    if not ofs.open(output_path):
        raise IOError(f"Cannot open: {output_path}")
    oechem.OEWriteMolecule(ofs, mol)
    ofs.close()
```
APIs used: OEMol, OESmilesToMol, OEOmegaOptions, SetMaxConfs, OEOmega, Build,
oemolostream, OEWriteMolecule

--- END EXAMPLES ---

Retrieved OmegaTK documentation context:
{context}"""  # {context} is filled at runtime with the retrieved documentation chunks

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),  # system instructions, rules, and few-shot examples
        MessagesPlaceholder(variable_name="chat_history"),  # slot for prior conversation messages
        ("human", "{input}"),  # current user question
    ])  # the final prompt template used to generate the answer

    def build_chain_input(inputs: dict) -> dict:
        context_str, context_docs = get_context(inputs)  # retrieve relevant doc chunks and format them
        return {
            "context": context_str,  # formatted documentation text injected into the system prompt
            "chat_history": inputs.get("chat_history", []),  # prior messages forwarded to the prompt
            "input": inputs["input"],  # current question forwarded to the prompt
            "_context_docs": context_docs,  # raw doc objects carried through for source URL extraction
        }  # dict satisfying all variable slots in qa_prompt

    rag_chain = RunnableLambda(build_chain_input) | {
        "answer": (
            RunnableLambda(lambda x: {
                "context": x["context"],  # pass context string to prompt template
                "chat_history": x["chat_history"],  # pass history to prompt template
                "input": x["input"],  # pass question to prompt template
            })
            | qa_prompt  # format all variables into the structured chat prompt
            | llm  # send the formatted prompt to Gemini
            | StrOutputParser()  # extract the plain answer string from the response
        ),
        "context": RunnableLambda(lambda x: x["_context_docs"]),  # pass raw docs through for source URL extraction
    }  # two parallel output branches: "answer" is the text, "context" is the retrieved docs

    return rag_chain  # return the assembled chain to the caller


@dataclass  # auto-generates __init__ from the fields below
class TestResult:
    tc: TestCase  # reference to the original test case that produced this result
    response: str  # the full text response returned by the RAG chain
    passed: bool  # True if all must_contain, must_not_contain, and expected_type checks passed
    failures: list[str]  # list of human-readable failure descriptions for any checks that failed
    elapsed: float  # wall-clock seconds taken to run this test case


def evaluate(tc: TestCase, response: str, elapsed: float) -> TestResult:
    failures = []  # accumulates failure messages; empty means all checks passed
    r_lower = response.lower()  # lowercase once for case-insensitive substring matching

    for term in tc.must_contain:  # check every required term
        if term.lower() not in r_lower:  # case-insensitive check
            failures.append(f"must_contain '{term}' not found")  # record which term was missing

    for term in tc.must_not_contain:  # check every forbidden term
        if term.lower() in r_lower:  # case-insensitive check
            failures.append(f"must_not_contain '{term}' was found")  # record which forbidden term appeared

    if tc.expected_type == "code" and "```python" not in response:  # code tests must produce a fenced code block
        failures.append("expected_type=code but no ```python block found")  # code block is the evidence of code generation
    elif tc.expected_type == "clarify" and "?" not in response:  # clarification tests must contain a question
        failures.append("expected_type=clarify but no question mark found")  # question mark is the evidence of clarification
    elif tc.expected_type == "decline" and "```python" in response:  # decline tests must not produce code
        failures.append("expected_type=decline but code block was generated")  # code block means the test failed to decline

    return TestResult(
        tc=tc,  # link back to the original test case
        response=response,  # store the full response for the report
        passed=len(failures) == 0,  # passed only if no checks failed
        failures=failures,  # list of failure descriptions or empty list
        elapsed=elapsed,  # time taken for this test case
    )


def run_tests():
    from langchain_core.messages import HumanMessage, AIMessage  # typed message classes needed to build history for multi-turn tests

    rag_chain = build_rag_chain()  # build or load the chain once; reused for all test cases
    results: list[TestResult] = []  # accumulates results for all test cases

    for tc in TEST_CASES:  # iterate over every defined test case in order
        print(f"\n{'='*60}")  # visual separator between test cases in the console
        print(f"[{tc.id}] {tc.category}")  # print the test ID and category
        print(f"Prompt: {tc.prompt[:80]}...")  # print the first 80 chars of the prompt for context

        history = [
            msg
            for human, ai in tc.history  # unpack each (human, assistant) pair from the test case's history list
            for msg in (HumanMessage(content=human), AIMessage(content=ai))  # convert each pair into typed message objects
        ]  # flat list of alternating HumanMessage and AIMessage objects

        t0 = time.time()  # record start time before invoking the chain
        try:
            result = rag_chain.invoke({
                "input": tc.prompt,  # send the test prompt as the current user input
                "chat_history": history,  # send injected history for multi-turn tests
            })
            response = result.get("answer", "")  # extract the answer text from the chain output dict
        except Exception as e:
            response = f"ERROR: {e}"  # capture exceptions as a response string so the test case still evaluates
        elapsed = time.time() - t0  # measure total time taken for this test case

        result = evaluate(tc, response, elapsed)  # run all pass/fail checks against the response
        results.append(result)  # add this result to the list for reporting

        status = "PASS" if result.passed else "FAIL"  # human-readable status label
        print(f"Status : {status}  ({elapsed:.1f}s)")  # print status and elapsed time
        if result.failures:  # only print failure details if there are any
            for f in result.failures:  # iterate over each failure message
                print(f"  ✗ {f}")  # print each failure with an X marker
        else:
            print("  ✓ All checks passed")  # confirm all checks passed when there are no failures

    return results  # return all results for report generation


def write_report(results: list[TestResult], path: str = "test_results.md"):
    passed = sum(1 for r in results if r.passed)  # count how many tests passed
    total = len(results)  # total number of tests run

    lines = [
        "# OmegaTK RAG Assistant — Test Results\n",  # markdown heading
        f"**{passed}/{total} tests passed**\n",  # summary count in bold
        "",
        "| ID | Category | Status | Time | Failures |",  # markdown table header
        "|----|----------|--------|------|----------|",  # markdown table separator
    ]
    for r in results:  # add one row per test result
        status = "✅ PASS" if r.passed else "❌ FAIL"  # emoji status for visual scanning
        failures = "; ".join(r.failures) if r.failures else "—"  # join failures with semicolons or dash if none
        lines.append(
            f"| {r.tc.id} | {r.tc.category} | {status} | {r.elapsed:.1f}s | {failures} |"
        )  # one markdown table row per result

    lines += ["", "---", ""]  # blank line, horizontal rule, blank line between table and detail sections
    for r in results:  # add a detailed section for every test result
        lines += [
            f"## {r.tc.id} — {r.tc.category}",  # section heading with test ID and category
            f"**Prompt:** {r.tc.prompt}",  # show the exact prompt that was sent
            "",
            f"**Status:** {'PASS' if r.passed else 'FAIL'}  |  **Time:** {r.elapsed:.1f}s",  # status and timing inline
            "",
        ]
        if r.failures:  # only add failures section if there are failures to show
            lines.append("**Failures:**")  # failures label
            for f in r.failures:  # one bullet per failure
                lines.append(f"- {f}")  # markdown list item for each failure
            lines.append("")  # blank line after failures list
        lines += [
            "**Response:**",  # response label
            "```",  # open code fence for plain text display
            textwrap.shorten(r.response, width=800, placeholder="... [truncated]"),  # cap long responses at 800 chars
            "```",  # close code fence
            "",  # blank line between sections
        ]

    with open(path, "w") as f:  # open the report file for writing
        f.write("\n".join(lines))  # write all lines joined by newlines
    print(f"\nReport written to {path}")  # confirm where the report was saved


if __name__ == "__main__":
    results = run_tests()  # run all test cases and collect results
    write_report(results)  # write the markdown report to test_results.md
    passed = sum(1 for r in results if r.passed)  # recount passes for the final summary line
    print(f"\n{'='*60}")  # visual separator before the final summary
    print(f"FINAL: {passed}/{len(results)} tests passed")  # print overall pass rate
