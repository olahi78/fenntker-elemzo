import os
import streamlit as st
import pandas as pd
import docx
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

st.set_page_config(page_title="Fenntker Forrásalapú Elemző", layout="wide")

fenntker_API_Key = st.secrets.get("fenntker_API_Key", os.environ.get("fenntker_API_Key", ""))
INDEX_DIR = "faiss_index"
MODEL_NAME = "gemini-3.5-flash-lite"

@st.cache_resource
def load_embeddings_and_db():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    if os.path.exists(INDEX_DIR):
        db = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
        return embeddings, db
    return embeddings, None

embeddings, base_vectorstore = load_embeddings_and_db()

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = base_vectorstore
if "no_match" not in st.session_state:
    st.session_state.no_match = False
if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""
if "last_mode" not in st.session_state:
    st.session_state.last_mode = ""

# Segédfüggvény a Gemini válasz tiszta szöveggé alakításához
def extract_text(raw_content):
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts = []
        for item in raw_content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(raw_content)

st.title("Dokumentumalapú Elemző és Tanulmányíró")

tab1, tab2 = st.tabs(["Kérdezés és Részletes Elemzés", "További fájlok hozzáadása (ideiglenes)"])

with tab1:
    mode = st.radio(
        "Válasz típusa:",
        ["Részletes elemző válasz / tanulmány", "Célzott kérdés-válasz"],
        horizontal=True
    )
    prompt = st.text_area(
        "Kérdés vagy részletes elemzési szempontok:",
        height=130,
        placeholder="Pl.: Foglald össze a feltöltött dokumentumok alapján..."
    )

    if st.button("1. Keresés a feltöltött dokumentumokban", type="primary"):
        st.session_state.no_match = False
        if not fenntker_API_Key:
            st.error("Hiányzik a `fenntker_API_Key` kulcs a Streamlit Secrets beállításokból!")
        elif not st.session_state.vectorstore:
            st.error("Az adatbázis üres. Ellenőrizd, hogy a `faiss_index` mappa fel van-e töltve a GitHubra!")
        elif not prompt.strip():
            st.warning("Írj be egy kérdést vagy elemzési szempontot!")
        else:
            with st.spinner("Keresés és elemzés a dokumentumok alapján..."):
                k_val = 25 if mode == "Részletes elemző válasz / tanulmány" else 10
                results_with_scores = st.session_state.vectorstore.similarity_search_with_score(prompt, k=k_val)
                relevant_docs = [doc for doc, score in results_with_scores if score < 1.85]

                if not relevant_docs:
                    st.session_state.no_match = True
                    st.session_state.last_prompt = prompt
                    st.session_state.last_mode = mode
                else:
                    context_text = "\n\n---\n\n".join(
                        [f"FORRÁS AZONOSÍTÓ: {d.metadata['source']}\nTARTALOM:\n{d.page_content}" for d in relevant_docs]
                    )
                    system_instruction = (
                        "TE EGY ZÁRT DOKUMENTUM-FELDOLGOZÓ RENDSZER VAGY. KÖTELEZŐ SZABÁLYOK:\n"
                        "1. KIZÁRÓLAG az alábbi 'FORRÁSOK' blokkban szereplő tényeket használhatod fel. Tilos bármilyen külső tudást hozzátenni.\n"
                        "2. Ha a kérdésre nincs meg a konkrét válasz a forrásokban, írd le pontosan és kizárólag ezt a kódot: 'NINCS_ADAT_A_FORRASOKBAN'\n"
                        "3. Ha van válasz, MINDEN EGYES mondat vagy állítás végén tüntesd fel a pontos forrást szögletes zárójelben (pl. [fajlnev.pdf (3. oldal)])."
                    )
                    llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=fenntker_API_Key, temperature=0.0)
                    full_prompt = f"{system_instruction}\n\nFELADAT MÓDJA: {mode}\n\nFORRÁSOK:\n{context_text}\n\nKÉRDÉS / ELEMZÉSI TÉMA:\n{prompt}"
                    
                    response = extract_text(llm.invoke(full_prompt).content)

                    if "NINCS_ADAT_A_FORRASOKBAN" in response:
                        st.session_state.no_match = True
                        st.session_state.last_prompt = prompt
                        st.session_state.last_mode = mode
                    else:
                        st.markdown(response)

    if st.session_state.no_match:
        st.warning(
            "**❌ Nincs találat a feltöltött dokumentumokban.**\n\n"
            "A megadott fájlok nem tartalmaznak erre a kérdésre vonatkozó konkrét adatot. "
            "**Szeretnéd, hogy az AI a saját külső tudásából keresse meg a választ?**"
        )
        if st.button("🌐 Igen, keressen az AI külső tudásból"):
            with st.spinner("Keresés az AI külső tudásából..."):
                system_instruction = (
                    "A felhasználó kifejezett engedélyével válaszolj a kérdésre az általános tudásod alapján. "
                    "A válasz elején egyértelműen jelezd: '⚠️ **Figyelem: Ez a válasz nem a feltöltött dokumentumokból, hanem az AI általános tudásából származik.**'\n"
                    "A válasz stílusát igazítsd a kért módhoz."
                )
                llm = ChatGoogleGenerativeAI(model=MODEL_NAME, google_api_key=fenntker_API_Key, temperature=0.2)
                ext_response = extract_text(llm.invoke(f"{system_instruction}\n\nMÓD: {st.session_state.last_mode}\n\nKÉRDÉS:\n{st.session_state.last_prompt}").content)
                st.session_state.no_match = False
                st.markdown(ext_response)

with tab2:
    st.caption("Megjegyzés: Az itt hozzáadott fájlok a munkamenet végéig maradnak meg. Végleges bővítéshez frissítsd a `faiss_index` mappát a GitHubon.")
    uploaded_files = st.file_uploader("Fájlok (PDF, DOCX, XLSX)", type=["pdf", "docx", "xlsx", "xls"], accept_multiple_files=True)
    if st.button("Hozzáadás") and uploaded_files:
        docs = []
        for uf in uploaded_files:
            fname = uf.name
            if fname.endswith(".pdf"):
                reader = PdfReader(uf)
                for i, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    if text.strip():
                        docs.append(Document(page_content=text, metadata={"source": f"{fname} ({i+1}. oldal)"}))
            elif fname.endswith(".docx"):
                doc = docx.Document(uf)
                text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
                if text.strip():
                    docs.append(Document(page_content=text, metadata={"source": fname}))
            elif fname.endswith((".xlsx", ".xls")):
                xls = pd.ExcelFile(uf)
                for sheet in xls.sheet_names:
                    df = pd.read_excel(xls, sheet_name=sheet)
                    if not df.empty:
                        docs.append(Document(page_content=df.to_markdown(index=False), metadata={"source": f"{fname} - {sheet}"}))
        if docs:
            splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=250)
            chunks = splitter.split_documents(docs)
            if st.session_state.vectorstore is None:
                st.session_state.vectorstore = FAISS.from_documents(chunks, embeddings)
            else:
                st.session_state.vectorstore.add_documents(chunks)
            st.success(f"Sikeresen hozzáadva: {len(docs)} dokumentumrész ({len(chunks)} szövegblokk).")
