import gradio as gr


def build_admin_panel():
    with gr.Column(visible=False) as admin_panel:
        gr.Markdown("## Admin Console")
        gr.Markdown(
            "Add participant keys to `user_db`, inspect language selections, "
            "questionnaires, and conversation history, or reset a key."
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=3):
                admin_status_md = gr.Textbox(
                    label="Status",
                    value="Ready.",
                    lines=1,
                    max_lines=2,
                    interactive=False,
                )
            with gr.Column(scale=1):
                admin_refresh_btn = gr.Button(
                    "Refresh",
                    variant="secondary",
                )
                admin_exit_btn = gr.Button(
                    "Back to Start Screen",
                    variant="primary",
                )

        with gr.Row(equal_height=True, visible=False):
            with gr.Column(scale=3):
                admin_add_key_box = gr.Textbox(
                    label="New User Key",
                    placeholder="key",
                    lines=1,
                    interactive=True,
                )
            with gr.Column(scale=1):
                admin_add_key_btn = gr.Button(
                    "Add User",
                    variant="primary",
                )

        admin_users_table = gr.Dataframe(
            headers=["User Key", "Language", "BFI-44 Progress", "O", "C", "E", "A", "N", "History Turns", "User Status"],
            datatype="str",
            value=[],
            interactive=False,
            label="User List",
        )

        with gr.Row(equal_height=True):
            with gr.Column(scale=3):
                admin_target_key_dd = gr.Dropdown(
                    choices=[],
                    value=None,
                    label="Select User to Inspect or Reset",
                    interactive=True,
                )
            with gr.Column(scale=1):
                admin_reset_key_btn = gr.Button(
                    "Reset User",
                    variant="secondary",
                )
                admin_delete_key_btn = gr.Button(
                    "Delete User",
                    variant="stop",
                )

        with gr.Tabs():
            with gr.Tab("Profile"):
                admin_profile_md = gr.Markdown("")
            with gr.Tab("BFI-44"):
                admin_q_md = gr.Markdown("")
            with gr.Tab("Conversation History"):
                admin_hist_md = gr.Markdown("")

    return {
        "admin_panel": admin_panel,
        "admin_exit_btn": admin_exit_btn,
        "admin_add_key_box": admin_add_key_box,
        "admin_add_key_btn": admin_add_key_btn,
        "admin_users_table": admin_users_table,
        "admin_target_key_dd": admin_target_key_dd,
        "admin_refresh_btn": admin_refresh_btn,
        "admin_reset_key_btn": admin_reset_key_btn,
        "admin_delete_key_btn": admin_delete_key_btn,
        "admin_status_md": admin_status_md,
        "admin_profile_md": admin_profile_md,
        "admin_q_md": admin_q_md,
        "admin_hist_md": admin_hist_md,
    }
