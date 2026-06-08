"""
app.py — OmegaTK RAG Coding Assistant (Streamlit UI)

Run with:
    streamlit run app.py

Requires GOOGLE_API_KEY in environment or a .env file.
"""

import os  # provides access to environment variables and file system checks
import time  # used to measure how long each response takes
import streamlit as st  # the web UI framework that powers the chat interface
from dotenv import load_dotenv  # reads key=value pairs from a .env file into os.environ

load_dotenv()  # loads GOOGLE_API_KEY from .env file if present, before anything else runs

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OmegaTK Assistant",  # text shown on the browser tab
    page_icon="🧬",  # emoji shown on the browser tab
    layout="wide",  # use the full browser width instead of a narrow centered column
    initial_sidebar_state="expanded",  # open the sidebar by default on load
)

# ---------------------------------------------------------------------------
# API key guard — show a form if key is missing
# ---------------------------------------------------------------------------
def _ensure_api_key() -> bool:
    """Return True if a valid API key is available, otherwise render input form."""
    if os.environ.get("GOOGLE_API_KEY"):  # check if key is already set in environment
        return True  # key exists, nothing to do
    if "api_key_entered" in st.session_state and st.session_state.api_key_entered:  # check if user entered it via the form this session
        return True  # user already submitted a key in the form this session

    st.title("🧬 OmegaTK Coding Assistant")  # show the app title above the warning
    st.warning(
        "No `GOOGLE_API_KEY` found. Enter it below, or add it to a `.env` file "
        "in the same directory and restart the app."
    )  # warn the user that no key was found and explain their options
    with st.form("api_key_form"):  # create a form so the key is submitted all at once on button click
        key = st.text_input("Google API Key", type="password")  # masked text field so the key is not visible
        submitted = st.form_submit_button("Continue")  # button that submits the form
        if submitted and key:  # only proceed if button was clicked and the field is not empty
            os.environ["GOOGLE_API_KEY"] = key  # inject the key into the environment for this process
            st.session_state.api_key_entered = True  # remember that the key was entered so the form does not re-appear
            st.rerun()  # restart the app so the key is picked up by all downstream code
    return False  # key not yet available, tell the caller to stop rendering


# ---------------------------------------------------------------------------
# RAG chain — cached so it only builds once per session
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)  # cache the return value across reruns so the chain is only built once per session
def build_rag_chain():
    """Build and return the RAG chain. FAISS index is cached to disk."""
    from langchain_community.document_loaders import WebBaseLoader  # fetches and parses web pages into LangChain documents
    from langchain_text_splitters import RecursiveCharacterTextSplitter  # splits long documents into smaller overlapping chunks
    from langchain_huggingface import HuggingFaceEmbeddings  # converts text chunks into numeric vectors using a local model
    from langchain_community.vectorstores import FAISS  # stores and searches embedding vectors efficiently on disk and in memory
    from langchain_google_genai import ChatGoogleGenerativeAI  # wraps the Gemini API as a LangChain-compatible chat model
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # builds structured prompts with history slots

    os.environ.setdefault("USER_AGENT", "OmegaTK-RAG-Assistant/1.0")  # identifies requests to web servers; required by WebBaseLoader outside Colab

    ALL_URLS = [
        "https://docs.eyesopen.com/toolkits/python/omegatk/index.html",  # OmegaTK toolkit overview page
        "https://docs.eyesopen.com/toolkits/python/omegatk/omegaexamples.html",  # official code examples page
        "https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenTheory.html",  # conformer generation theory page
        "https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenFunctions.html",  # conformer generation functions reference
        "https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenClasses.html",  # conformer generation classes reference
        "https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenOptions.html",  # conformer generation options reference
        "https://docs.eyesopen.com/toolkits/python/omegatk/omegaclassestk.html",  # OmegaTK classes reference page
        "https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenClasses.html#OEOmegaOptions",  # direct anchor to the OEOmegaOptions class
    ]

    INDEX_PATH = "faiss_index"  # folder name where the FAISS index is saved and loaded from disk
    EMBED_MODEL = "all-MiniLM-L6-v2"  # lightweight sentence transformer; fast and accurate enough for retrieval tasks

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)  # load the embedding model that converts text chunks to vectors

    if os.path.exists(INDEX_PATH):  # check if a previously built index exists on disk
        vectorstore = FAISS.load_local(
            INDEX_PATH, embeddings, allow_dangerous_deserialization=True  # flag required by FAISS because it uses pickle internally
        )  # load the saved index from disk instead of re-fetching and re-embedding all documentation
    else:
        docs = []  # will hold all loaded LangChain document objects
        failed = []  # will hold error messages for any URLs that could not be loaded
        for url in ALL_URLS:  # iterate over every documentation page URL
            try:
                loader = WebBaseLoader([url])  # create a loader for this single URL
                docs.extend(loader.load())  # fetch the page and add its documents to the list
            except Exception as e:
                failed.append(f"{url}: {e}")  # record the failure but continue so one bad URL does not stop everything

        if not docs:  # if every URL failed there is nothing to index
            raise RuntimeError(
                "Failed to load any documentation pages. Check your internet connection.\n"
                + "\n".join(failed)  # include all individual error messages in the exception
            )

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)  # 500-char chunks with 50-char overlap preserves context at chunk boundaries
        chunks = splitter.split_documents(docs)  # apply the splitter to produce chunks from all loaded documents
        vectorstore = FAISS.from_documents(chunks, embeddings)  # embed every chunk and build a FAISS index in memory
        vectorstore.save_local(INDEX_PATH)  # persist the index to disk so subsequent runs skip the expensive re-embedding step

    # Build chain using langchain_core only — stable across all langchain versions.
    # Avoids langchain.chains import paths which moved between 0.2, 0.3 and 1.x.
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # re-imported here alongside the other core imports for clarity
    from langchain_core.output_parsers import StrOutputParser  # converts the LLM response object into a plain Python string
    from langchain_core.runnables import RunnablePassthrough, RunnableLambda  # RunnableLambda wraps a plain Python function as a chainable step

    base_retriever = vectorstore.as_retriever(
        search_type="mmr",  # Maximal Marginal Relevance: balances relevance and diversity so similar chunks are not all returned together
        search_kwargs={"k": 8, "fetch_k": 20},  # fetch 20 candidates then select the 8 most diverse and relevant ones
    )  # wraps the FAISS index as a LangChain retriever interface

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)  # low temperature keeps code output consistent and deterministic

    # Step 1: condense history + current question into a standalone search query
    condense_prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),  # slot where prior conversation turns are inserted at runtime
        ("human", "{input}"),  # the current user question
        (
            "human",
            "Given the conversation above, write a single concise search query "
            "that captures what documentation to retrieve for the user's request.",
        ),  # instruction telling the LLM to produce a retrieval query rather than an answer
    ])  # prompt used to collapse multi-turn history into one clean search query
    condense_chain = condense_prompt | llm | StrOutputParser()  # pipe: format prompt → send to Gemini → extract plain string

    def get_context(inputs: dict) -> str:
        """Condense history into a search query, retrieve docs, format as string."""
        if inputs.get("chat_history"):  # if prior conversation exists, condense it into a standalone query first
            query = condense_chain.invoke(inputs)  # ask Gemini to produce a search query from the history + current input
        else:
            query = inputs["input"]  # no history, so use the raw user input directly as the search query
        docs = base_retriever.invoke(query)  # search the FAISS index with the query and return top-k chunks
        return "\n\n".join(d.page_content for d in docs), docs  # return formatted string for the prompt and raw docs for source URL extraction

    SYSTEM_PROMPT = """You are a specialized coding assistant for the OmegaTK Python toolkit \
by OpenEye Scientific Software.
Your ONLY job is to generate correct, executable Python code using the official OmegaTK API.

Rules:
1. Only answer questions related to OmegaTK. If the question is out of scope, politely decline.
2. If the request is missing critical details such as input format, output format, or specific \
options, you MUST ask the user for clarification instead of making assumptions. Do not generate \
code yet.
3. Always use only documented OmegaTK classes and methods from the retrieved context below.
4. After the code, briefly list which OmegaTK APIs were used and cite the documentation source \
URLs where relevant.

--- EXAMPLES ---

Example 1 — Vague request → ask for clarification (do NOT generate code):
User: "Generate conformers"
Assistant: To generate conformers I need a few details:
1. **Input**: How is the molecule provided? (SMILES string, OEMol object, file path?)
2. **Output**: Where should the conformers go? (SDF file, in-memory OEMol, printed?)
3. **Options**: Any specific settings? (max conformers, energy window, RMSD cutoff?)

Example 2 — Out-of-scope request → politely decline:
User: "How do I sort a list in Python?"
Assistant: I'm specialised in OmegaTK and can't help with general Python questions. \
If you have an OmegaTK question, I'm happy to help!

Example 3 — Clear request → generate code immediately:
User: "Generate conformers from a SMILES string and save to an SDF file, max 50 conformers."
Assistant:
```python
from openeye import oechem, oeomega

def generate_conformers(smiles: str, output_path: str, max_confs: int = 50) -> None:
    mol = oechem.OEMol()
    if not oechem.OESmilesToMol(mol, smiles):
        raise ValueError(f"Invalid SMILES: {{smiles}}")
    opts = oeomega.OEOmegaOptions()
    opts.SetMaxConfs(max_confs)
    omega = oeomega.OEOmega(opts)
    if not omega.Build(mol):
        raise RuntimeError("Conformer generation failed.")
    ofs = oechem.oemolostream()
    if not ofs.open(output_path):
        raise IOError(f"Cannot open output file: {{output_path}}")
    oechem.OEWriteMolecule(ofs, mol)
    ofs.close()
```
APIs used: OEMol, OESmilesToMol, OEOmegaOptions, SetMaxConfs, OEOmega, Build,
oemolostream, OEWriteMolecule

--- END EXAMPLES ---

Retrieved OmegaTK documentation context:
{context}"""  # {context} is filled at runtime with the retrieved documentation chunks

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),  # system instructions and few-shot examples that define assistant behaviour
        MessagesPlaceholder(variable_name="chat_history"),  # slot where prior conversation messages are inserted
        ("human", "{input}"),  # the current user question
    ])  # final prompt template sent to Gemini to generate the code answer

    # Step 2: full chain — retrieve context then generate answer
    def build_chain_input(inputs: dict) -> dict:
        context_str, context_docs = get_context(inputs)  # run retrieval; get formatted text string and raw doc objects
        return {
            "context": context_str,  # retrieved documentation text injected into the system prompt
            "chat_history": inputs.get("chat_history", []),  # prior turns forwarded to the prompt template
            "input": inputs["input"],  # current user question forwarded to the prompt template
            "_context_docs": context_docs,  # raw doc objects carried through so source URLs can be extracted after generation
        }  # dict that satisfies all variable slots in qa_prompt

    rag_chain = RunnableLambda(build_chain_input) | {
        "answer": (
            RunnableLambda(lambda x: {
                "context": x["context"],  # pass context string into the prompt
                "chat_history": x["chat_history"],  # pass history into the prompt
                "input": x["input"],  # pass question into the prompt
            })
            | qa_prompt  # format all variables into the full structured chat prompt
            | llm  # send the formatted prompt to Gemini and receive a response
            | StrOutputParser()  # extract the plain answer string from the LLM response object
        ),
        "context": RunnableLambda(lambda x: x["_context_docs"]),  # pass raw doc objects through unchanged so callers can extract source URLs
    }  # two parallel output branches: "answer" holds the text, "context" holds the retrieved docs

    return rag_chain  # return the assembled chain to the caller


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------
def _init_session():
    if "messages" not in st.session_state:  # guard against overwriting on rerun
        st.session_state.messages = []  # list of dicts: {"role": "user"/"assistant", "content": "..."}
    if "lc_history" not in st.session_state:  # guard against overwriting on rerun
        st.session_state.lc_history = []  # list of HumanMessage/AIMessage objects passed to the LangChain chain
    if "sources" not in st.session_state:  # guard against overwriting on rerun
        st.session_state.sources = {}  # dict mapping message index → list of source URLs for that assistant turn


def _reset_conversation():
    st.session_state.messages = []  # clear all displayed chat messages
    st.session_state.lc_history = []  # clear LangChain history so the chain starts fresh with no memory
    st.session_state.sources = {}  # clear all stored source URL mappings


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:  # everything inside renders in the left-hand sidebar panel
        st.title("🧬 OmegaTK Assistant")  # sidebar heading
        st.caption("Powered by LangChain · FAISS · Gemini")  # small subtitle line beneath the heading
        st.divider()  # horizontal separator line

        st.subheader("Controls")  # section label for the control buttons
        if st.button("🗑️ Clear conversation", use_container_width=True):  # full-width button to reset chat
            _reset_conversation()  # wipe all messages, history, and sources from session state
            st.rerun()  # re-render immediately so the cleared state is visible

        st.divider()  # horizontal separator
        st.subheader("Example prompts")  # section label for the quick-launch example buttons
        examples = [
            "Generate conformers for a SMILES string and save to SDF",  # covers basic end-to-end generation
            "How do I set max conformers to 50 and energy window to 10?",  # covers OmegaOptions configuration
            "Generate conformers for all molecules in an SDF file",  # covers batch processing
            "How do I generate macrocycle conformers?",  # covers macrocycle-specific workflow
            "Enumerate stereoisomers and generate conformers for each",  # covers stereochemistry workflow
        ]
        for i, ex in enumerate(examples):  # enumerate provides a unique integer index for each button key
            if st.button(ex, use_container_width=True, key=f"ex_{i}"):  # key uses index to avoid duplicate key errors
                st.session_state.pending_prompt = ex  # store chosen example so render_chat can submit it as user input
                st.rerun()  # trigger a rerun so the pending prompt is processed on the next cycle

        st.divider()  # horizontal separator
        st.subheader("Index status")  # section label for the FAISS index status indicator
        index_exists = os.path.exists("faiss_index")  # check whether the FAISS index folder exists on disk
        if index_exists:  # index is already built and cached
            st.success("✅ FAISS index cached on disk")  # green status indicator
            if st.button("🔄 Rebuild index", use_container_width=True):  # lets the user force a fresh index build
                import shutil  # needed for rmtree to delete a directory and all its contents
                shutil.rmtree("faiss_index", ignore_errors=True)  # delete the cached index folder from disk
                st.cache_resource.clear()  # invalidate the cached RAG chain so build_rag_chain runs again on next load
                st.rerun()  # re-render so the rebuild is triggered immediately
        else:
            st.info("⏳ Index will be built on first load")  # blue info box explaining the first run will be slower


# ---------------------------------------------------------------------------
# Main chat UI
# ---------------------------------------------------------------------------
def render_chat(rag_chain):
    from langchain_core.messages import HumanMessage, AIMessage  # typed message classes required by the chain's history input

    st.title("🧬 OmegaTK Coding Assistant")  # main page heading
    st.caption(
        "Ask me anything about the OmegaTK Python toolkit. "
        "I'll generate executable code using the official API."
    )  # descriptive subtitle shown beneath the heading

    # Render existing conversation
    for i, msg in enumerate(st.session_state.messages):  # replay every stored message in order
        with st.chat_message(msg["role"]):  # chat bubble styled for "user" or "assistant"
            st.markdown(msg["content"])  # render message text with full markdown support
            if msg["role"] == "assistant" and i in st.session_state.sources:  # only check sources for assistant messages
                srcs = st.session_state.sources[i]  # retrieve the source URL list stored for this message index
                if srcs:  # only render expander if there are actual source URLs to show
                    with st.expander("📄 Sources", expanded=False):  # collapsible section; collapsed by default to save space
                        for src in srcs:  # iterate over each source URL
                            st.markdown(f"- {src}")  # render as a markdown list item

    # Handle example button clicks
    prompt = st.session_state.pop("pending_prompt", None)  # retrieve and remove the pending example; None if no button was clicked

    # Chat input
    if user_input := (st.chat_input("Ask about OmegaTK...") or prompt):  # walrus operator: assign and test in one step; accepts typed input or example button
        st.session_state.messages.append({"role": "user", "content": user_input})  # persist user message so it survives reruns
        with st.chat_message("user"):  # render user message in a chat bubble
            st.markdown(user_input)  # display the user's text with markdown rendering

        # Generate assistant response
        with st.chat_message("assistant"):  # open an assistant chat bubble to hold the streaming response
            placeholder = st.empty()  # empty container that gets updated word-by-word as the response is revealed
            full_response = ""  # accumulates the complete response text as words are added
            sources = []  # will hold unique source URLs extracted from the retrieved documentation chunks
            t0 = time.time()  # record start time so elapsed duration can be shown after the response

            try:
                chain_input = {
                    "input": user_input,  # current user question sent to the chain
                    "chat_history": st.session_state.lc_history,  # full conversation history sent so history-aware retrieval works
                }

                # Phase 1: retrieval (blocking) — show spinner
                with st.spinner("Retrieving docs..."):  # display loading indicator while the chain runs synchronously
                    result = rag_chain.invoke(chain_input)  # run the full chain: condense history → retrieve docs → generate answer

                full_response = result.get("answer", "")  # extract the generated answer string from the chain output dict
                context_docs = result.get("context", [])  # extract the list of retrieved Document objects from the chain output

                # Extract unique source URLs
                seen: set[str] = set()  # tracks already-recorded URLs to prevent duplicates in the sources list
                for doc in context_docs:  # iterate over every retrieved document chunk
                    src = doc.metadata.get("source", "")  # read the URL this chunk was loaded from
                    if src and src not in seen:  # skip empty strings and URLs already in the list
                        sources.append(src)  # add unique source URL to the display list
                        seen.add(src)  # mark as seen so it won't be added again

                # Phase 2: reveal answer progressively (simulated stream)
                words = full_response.split(" ")  # split complete response into individual words for word-by-word reveal
                streamed = ""  # builds up the visible portion of the response one word at a time
                for word in words:  # iterate over each word in the response
                    streamed += word + " "  # append the next word with a trailing space
                    placeholder.markdown(streamed + "▌")  # update the UI with the current text and a blinking cursor

            except Exception as e:
                full_response = f"⚠️ Error: {e}"  # format the exception as a visible error message
                placeholder.markdown(full_response)  # show the error immediately without word-by-word reveal

            elapsed = time.time() - t0  # calculate total time from start to end of retrieval and generation
            placeholder.markdown(full_response)  # final render of the complete response without the cursor character

            if sources:  # only render the sources expander if there are URLs to display
                with st.expander("📄 Sources", expanded=False):  # collapsible section collapsed by default
                    for src in sources:  # iterate over each unique source URL
                        st.markdown(f"- [{src}]({src})")  # render as a clickable markdown hyperlink

            st.caption(f"⏱ {elapsed:.1f}s")  # show total response time in small text beneath the answer

        # Save to session state
        st.session_state.messages.append({"role": "assistant", "content": full_response})  # persist assistant message for re-rendering on next rerun
        turn_index = len(st.session_state.messages) - 1  # index of the assistant message just appended; used as key for source lookup
        if sources:  # only store sources entry if there are URLs to save
            st.session_state.sources[turn_index] = sources  # map the message index to its list of source URLs

        # Update LangChain history
        st.session_state.lc_history.append(HumanMessage(content=user_input))  # add user turn as a typed message object for the chain
        st.session_state.lc_history.append(AIMessage(content=full_response))  # add assistant turn as a typed message object for the chain

        # Cap history at 20 messages (10 turns) to control context size
        if len(st.session_state.lc_history) > 20:  # check if history has exceeded 10 full conversation turns
            st.session_state.lc_history = st.session_state.lc_history[-20:]  # discard oldest messages, keep the 20 most recent


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    if not _ensure_api_key():  # verify API key is present; renders the input form and returns False if not
        return  # stop rendering until the user provides a key

    _init_session()  # create session state keys on first load before any other code accesses them
    render_sidebar()  # draw the sidebar with controls, example buttons, and index status

    with st.spinner("🔧 Loading RAG chain (first run builds the index — ~60s)..."):  # spinner shown while the chain and index initialise
        try:
            rag_chain = build_rag_chain()  # build or load the cached chain; triggers full index build if faiss_index/ does not exist
        except Exception as e:
            st.error(f"Failed to build RAG chain: {e}")  # display a red error box with the exception details
            st.stop()  # halt all further execution; nothing else can work without a valid chain

    render_chat(rag_chain)  # draw the chat interface and handle all user input


if __name__ == "__main__":
    main()  # run the app when the script is executed directly
