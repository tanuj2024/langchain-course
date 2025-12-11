import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
load_dotenv()


def main():
    #print("Hello from langchain-course!")
    #print(os.environ.get("OPENAI_API_KEY"))

    information="""
    
    Darshita Joshi lives in North Andover, Massachusetts, and was born in 2012 in Bangalore, India. She is an exceptionally sharp and creative individual who began showing her talents at a very young age by writing poems and creating beautiful drawings. In third grade, she even made her own books, showcasing her imagination and artistic skills. Darshita also developed a strong interest in music and learned to play the flute very well. Her enthusiasm extends beyond academics and arts into sports; she started Taekwondo at the age of four and has since earned a second-degree black belt. She has won numerous medals in Taekwondo tournaments and is capable of performing advanced techniques, including head-level kicks. In addition to her martial arts achievements, she has excelled in academics, consistently earning top grades, and has won her school’s spelling bee championship. She also earned a gold medal in the Grade 6 Horns Metal Amp Yard Dash event. Currently, Darshita studies at North Andover Middle School, where she continues to perform exceptionally well. She shares a close bond with her younger brother, Ryan Joshi, and loves playing with him. Known for her sense of humor, Darshita enjoys making jokes, even if they sometimes leave others puzzled.
Darshita has many favorites that reflect her vibrant personality. Her favorite colors are purple, blue, black, and red. She loves wearing shorts and T-shirts as her favorite type of clothing. Her favorite food is chicken Alfredo pasta, and her best friends are Alexis and Lana. When it comes to entertainment, her favorite movie is Interstellar, and her favorite animal is the red panda. She enjoys reading, and her favorite books are The Hunger Games series. In music, she loves listening to Eminem, and her favorite TV shows include Young Sheldon and Peppa Pig. For games, she enjoys playing Geometry Dash, as well as participating in field hockey and Taekwondo. Her favorite places to visit are the Caribbean and other warm destinations, and among her favorite things are socks, which she finds fun and cozy. Outside of school and extracurricular activities, she loves eating out, traveling, visiting beaches, hiking, and going on cruises, with Caribbean cruises being her favorite. Darshita is a kind-hearted person with a vibrant personality and a passion for learning, creativity, and adventure.
"""

    summary_template_string="""
Given the following information {information} about a person, summarize the information in a concise manner:
1) a short summary of the person's life
2) a list of the person's major accomplishments



"""
    summary_template_runnable=PromptTemplate( template=summary_template_string, input_variables=["information"])


    #llm=ChatOpenAI(model="gpt-5-mini", temperature=0)
    llm=ChatOllama(model="gemma3:270m", temperature=0)

    chain=summary_template_runnable | llm 
    response=chain.invoke({"information": information})
    print(response.content)

if __name__ == "__main__":
    main()
