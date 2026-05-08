import pandas as pd
import random
import os

random.seed(42)

# Resume templates for each category
templates = {
    "Data Science": {
        "skills": ["python", "machine learning", "deep learning", "tensorflow", "pytorch", "pandas", "numpy", "scikit-learn", "data analysis", "statistics", "sql", "tableau", "power bi", "nlp", "computer vision", "keras", "matplotlib", "jupyter", "r programming", "big data", "hadoop", "spark"],
        "titles": ["data scientist", "ml engineer", "data analyst", "research scientist", "ai engineer"],
        "experience": ["built predictive models", "developed machine learning pipelines", "analyzed large datasets", "created data visualizations", "trained neural networks", "performed statistical analysis", "deployed ml models to production", "feature engineering", "model optimization", "a/b testing"]
    },
    "Web Development": {
        "skills": ["html", "css", "javascript", "react", "angular", "vue.js", "node.js", "express", "mongodb", "mysql", "rest api", "graphql", "typescript", "bootstrap", "tailwind", "webpack", "git", "docker", "aws", "responsive design", "sass", "redux"],
        "titles": ["web developer", "frontend developer", "backend developer", "full stack developer", "software engineer"],
        "experience": ["built responsive web applications", "developed rest apis", "created single page applications", "implemented user authentication", "optimized website performance", "deployed applications to cloud", "designed database schemas", "integrated third party apis", "managed version control", "built e-commerce platforms"]
    },
    "Mobile App Development": {
        "skills": ["android", "ios", "swift", "kotlin", "react native", "flutter", "dart", "java", "firebase", "sqlite", "rest api", "xcode", "android studio", "ui/ux design", "push notifications", "app store deployment", "material design", "core data"],
        "titles": ["mobile developer", "android developer", "ios developer", "app developer", "mobile engineer"],
        "experience": ["developed android applications", "built ios apps using swift", "created cross platform apps with flutter", "implemented push notifications", "integrated payment gateways", "published apps to play store", "designed mobile ui/ux", "optimized app performance", "built offline first applications", "implemented real time chat features"]
    },
    "Cyber Security": {
        "skills": ["penetration testing", "network security", "ethical hacking", "firewalls", "encryption", "siem", "vulnerability assessment", "incident response", "malware analysis", "wireshark", "nmap", "metasploit", "kali linux", "iso 27001", "compliance", "risk assessment", "forensics", "ids/ips", "vpn", "oauth"],
        "titles": ["security analyst", "cybersecurity engineer", "penetration tester", "security consultant", "information security analyst"],
        "experience": ["conducted penetration testing", "performed vulnerability assessments", "monitored network security", "implemented security policies", "responded to security incidents", "configured firewalls and ids", "performed forensic analysis", "conducted security audits", "managed siem tools", "developed incident response plans"]
    },
    "Cloud Computing": {
        "skills": ["aws", "azure", "google cloud", "docker", "kubernetes", "terraform", "ansible", "jenkins", "ci/cd", "linux", "devops", "microservices", "serverless", "lambda", "ec2", "s3", "cloudformation", "monitoring", "load balancing", "auto scaling"],
        "titles": ["cloud engineer", "devops engineer", "cloud architect", "site reliability engineer", "infrastructure engineer"],
        "experience": ["designed cloud infrastructure", "implemented ci/cd pipelines", "managed kubernetes clusters", "automated deployments with terraform", "optimized cloud costs", "migrated applications to cloud", "configured auto scaling", "set up monitoring and alerting", "managed containerized applications", "designed disaster recovery plans"]
    },
    "Database Administration": {
        "skills": ["sql", "mysql", "postgresql", "mongodb", "oracle", "sql server", "redis", "cassandra", "database design", "query optimization", "backup recovery", "replication", "indexing", "stored procedures", "etl", "data warehousing", "normalization", "migration"],
        "titles": ["database administrator", "dba", "database engineer", "data engineer", "database developer"],
        "experience": ["managed production databases", "optimized slow queries", "implemented backup strategies", "designed database schemas", "performed database migrations", "configured replication", "monitored database performance", "created stored procedures", "managed data warehouses", "implemented database security"]
    },
    "UI/UX Design": {
        "skills": ["figma", "sketch", "adobe xd", "photoshop", "illustrator", "wireframing", "prototyping", "user research", "usability testing", "interaction design", "visual design", "design systems", "accessibility", "responsive design", "information architecture", "user personas", "a/b testing", "invision"],
        "titles": ["ui designer", "ux designer", "product designer", "ui/ux designer", "design lead"],
        "experience": ["designed user interfaces", "conducted user research", "created wireframes and prototypes", "performed usability testing", "built design systems", "improved user experience", "designed responsive layouts", "created user personas", "conducted a/b tests on designs", "collaborated with development teams"]
    },
    "Project Management": {
        "skills": ["agile", "scrum", "jira", "trello", "kanban", "risk management", "stakeholder management", "budgeting", "ms project", "confluence", "resource allocation", "pmp", "prince2", "communication", "leadership", "sprint planning", "roadmap", "okr"],
        "titles": ["project manager", "scrum master", "program manager", "product manager", "delivery manager"],
        "experience": ["managed cross functional teams", "delivered projects on time and budget", "conducted sprint planning", "managed project risks", "created project roadmaps", "facilitated daily standups", "managed stakeholder expectations", "implemented agile methodologies", "tracked project metrics", "coordinated release planning"]
    },
    "Networking": {
        "skills": ["cisco", "routing", "switching", "tcp/ip", "dns", "dhcp", "vpn", "lan/wan", "firewall", "network monitoring", "ccna", "ccnp", "ospf", "bgp", "vlan", "network troubleshooting", "wireshark", "load balancing", "sdwan"],
        "titles": ["network engineer", "network administrator", "network architect", "systems engineer", "it infrastructure engineer"],
        "experience": ["configured cisco routers and switches", "managed enterprise networks", "troubleshot network issues", "implemented vpn solutions", "designed network architecture", "monitored network performance", "managed firewall rules", "configured vlans", "implemented network security", "performed network capacity planning"]
    },
    "Machine Learning": {
        "skills": ["python", "tensorflow", "pytorch", "keras", "scikit-learn", "deep learning", "neural networks", "cnn", "rnn", "lstm", "transformer", "bert", "gpt", "reinforcement learning", "computer vision", "nlp", "opencv", "hugging face", "mlops", "model deployment"],
        "titles": ["ml engineer", "ai researcher", "deep learning engineer", "nlp engineer", "computer vision engineer"],
        "experience": ["developed deep learning models", "fine tuned transformer models", "built computer vision systems", "implemented nlp pipelines", "deployed models using mlops", "trained gan models", "built recommendation systems", "implemented reinforcement learning agents", "optimized model inference", "published research papers on ml"]
    },
}

def generate_resume(category):
    t = templates[category]
    num_skills = random.randint(6, 12)
    skills = random.sample(t["skills"], min(num_skills, len(t["skills"])))
    title = random.choice(t["titles"])
    num_exp = random.randint(3, 6)
    experiences = random.sample(t["experience"], min(num_exp, len(t["experience"])))
    years = random.randint(1, 10)

    education_options = [
        "bachelor of science in computer science",
        "master of science in information technology",
        "bachelor of engineering in software engineering",
        "master of science in data science",
        "bachelor of technology in computer engineering",
        "phd in computer science",
        "master of business administration",
        "bachelor of science in mathematics",
    ]
    education = random.choice(education_options)

    resume = f"{title} with {years} years of experience. "
    resume += f"Education: {education}. "
    resume += f"Skills: {', '.join(skills)}. "
    resume += "Experience: " + ". ".join(experiences) + ". "
    resume += f"Passionate about {category.lower()} and continuous learning."

    return resume

# Generate dataset
data = []
for category in templates:
    for _ in range(150):  # 150 resumes per category
        resume = generate_resume(category)
        data.append({"Category": category, "Resume": resume})

df = pd.DataFrame(data)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("ResumeDataset.csv", index=False)

print(f"Generated {len(df)} resumes across {df['Category'].nunique()} categories")
print(df["Category"].value_counts())
print("\nSaved to ResumeDataset.csv")
