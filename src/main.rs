use reqwest::Client;
use std::io::{self, Write};
use roai::{Message, Model, ReasoningEffort, Role};

const MAX_OUTPUT_TOKENS: u32 = 4096;
const EXIT_KEYWORDS: &[&str] = &["exit", "x", ":q", "quit"];
const YOU_PREFIX: &str = "\u{001b}[1;34mYou:\u{001b}[0m ";
const BOT_PREFIX: &str = "\u{001b}[1;38;5;208mBot:\u{001b}[0m";

#[tokio::main]
async fn main() -> roai::Result<()> {
    let client = Client::new();

    let model = Model::builder("gpt-5.1", client)?
        .reasoning_effort(ReasoningEffort::Medium)
        .max_output_tokens(MAX_OUTPUT_TOKENS)
        .build()?;

    let mut conversation: Vec<Message> = Vec::new();
    let mut buffer = String::new();

    println!("Chat ready. Type your message (exit/x/:q/quit to leave).");

    loop {
        print!("{YOU_PREFIX}");
        io::stdout().flush()?;

        buffer.clear();
        io::stdin().read_line(&mut buffer)?;
        let input = buffer.trim();

        if input.is_empty() {
            continue;
        }

        let lower = input.to_lowercase();
        if EXIT_KEYWORDS.contains(&lower.as_str()) {
            break;
        }

        conversation.push(Message::content(Role::User, input));

        let reply = model.generate(&conversation).await?;

        if let Some(text) = reply.assistant_text() {
            println!("{BOT_PREFIX}");
            println!("{text}");
        } else {
            println!("{BOT_PREFIX}");
            println!("<no assistant text returned>");
        }

        conversation.extend(reply.messages);
    }

    Ok(())
}
