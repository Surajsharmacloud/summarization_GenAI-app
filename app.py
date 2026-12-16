import validators,streamlit as st 
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader,UnstructuredURLLoader

#streamlit app
st.set_page_config(
    page_title="Summarize Text from Youtube or Website"
)
st.title("Smart URL Summarizer")
st.subheader("Enter the URL for  its summary!")
#get the groq api key
with st.sidebar:
    api_key=st.text_input("Enter the Groq api key")
    if not api_key:
        st.warning("Enter Groq api key!!")
        st.stop()

llm=ChatGroq(
    model="qwen/qwen3.8-27b",
    streaming=True,
    temperature=0.3,
    api_key=api_key
)
prompt_template=""" 
Provide a summary of the following content in 500 words
and also provide the title of the summary.Keep the title in bold font and change the font to thesis type text
content:{text}

"""
prompt=PromptTemplate(
    template=prompt_template,
    input_variables=["text"]
)

generic_url=st.text_input("URL",label_visibility="collapsed")

if st.button("Summarize "):
    #validate all the inputs:
    try:
        if not api_key.strip() or not generic_url.strip():
            st.warning("Please provide the  prerquisites!")
        elif not validators.url(generic_url):
            st.error("Please enter a valid URL!.(It can be a YT video url or website url)")
            st.stop()
        else:
            st.success("✅Prerequisites Provided..Now You can go ahead!")
            try:
                with st.spinner("🤖 Summarizing..."):
                    if "youtube.com" in generic_url:
                        loader=YoutubeLoader.from_youtube_url(generic_url,add_video_info=False)
                    else:
                        loader=UnstructuredURLLoader(
                            urls=[generic_url],ssl_verify=False,
                            )
                    docs=loader.load()
                    chain=load_summarize_chain(
                        llm,
                        chain_type="stuff",
                        prompt=prompt
                    )
                    summary=chain.invoke(docs)
                    st.code(summary["output_text"],language=None)
                    st.success("Summarization is complete!")


            except Exception as e:
                st.code(st.exception(f"Error:{e}"),language=None)
    except Exception as e:
        st.exception(f"Error:{e}")


