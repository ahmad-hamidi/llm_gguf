package com.example.llamandroid

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.launch

data class ChatMessage(
    val fromUser: Boolean,
    val text: String
)

data class ChatUiState(
    val messages: List<ChatMessage> = emptyList(),
    val isLoading: Boolean = false
)

class ChatViewModel(
    private val llm: LocalLlmManager
) : ViewModel() {

    var uiState by mutableStateOf(ChatUiState())
        private set

    init {
        viewModelScope.launch {
            try {
                llm.initIfNeeded()
            } catch (e: Exception) {
                uiState = uiState.copy(
                    messages = uiState.messages + ChatMessage(
                        fromUser = false,
                        text = "Gagal init model: ${'$'}{e.message}"
                    )
                )
            }
        }
    }

    fun sendMessage(text: String) {
        if (text.isBlank()) return

        uiState = uiState.copy(
            messages = uiState.messages + ChatMessage(true, text),
            isLoading = true
        )

        viewModelScope.launch {
            try {
                val reply = llm.generate(text)
                uiState = uiState.copy(
                    messages = uiState.messages + ChatMessage(false, reply),
                    isLoading = false
                )
            } catch (e: Exception) {
                uiState = uiState.copy(
                    messages = uiState.messages + ChatMessage(
                        false,
                        "Error: ${e.message}"
                    ),
                    isLoading = false
                )
            }
        }
    }

    override fun onCleared() {
        super.onCleared()
        llm.release()
    }
}

class MainActivity : ComponentActivity() {

    private val viewModel: ChatViewModel by viewModels {
        object : ViewModelProvider.Factory {
            @Suppress("UNCHECKED_CAST")
            override fun <T : ViewModel> create(modelClass: Class<T>): T {
                val manager = LocalLlmManager(applicationContext)
                return ChatViewModel(manager) as T
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    ChatScreen(viewModel)
                }
            }
        }
    }
}

@Composable
fun ChatScreen(viewModel: ChatViewModel) {
    val state = viewModel.uiState
    var input by remember { mutableStateOf("") }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(8.dp)
    ) {
        Text(
            "Llama.cpp Local Chat",
            style = MaterialTheme.typography.titleLarge,
            modifier = Modifier.fillMaxWidth(),
            textAlign = TextAlign.Center
        )

        Spacer(Modifier.height(8.dp))

        LazyColumn(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
        ) {
            items(state.messages) { msg ->
                val align = if (msg.fromUser) Alignment.CenterEnd else Alignment.CenterStart
                val color = if (msg.fromUser) MaterialTheme.colorScheme.primaryContainer
                else MaterialTheme.colorScheme.secondaryContainer

                Box(
                    modifier = Modifier.fillMaxWidth(),
                    contentAlignment = align
                ) {
                    Surface(
                        color = color,
                        shape = MaterialTheme.shapes.medium,
                        tonalElevation = 2.dp,
                        modifier = Modifier
                            .padding(4.dp)
                            .widthIn(max = 280.dp)
                    ) {
                        Text(
                            msg.text,
                            modifier = Modifier.padding(8.dp)
                        )
                    }
                }
            }
        }

        if (state.isLoading) {
            LinearProgressIndicator(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 4.dp)
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 4.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            OutlinedTextField(
                value = input,
                onValueChange = { input = it },
                modifier = Modifier.weight(1f),
                placeholder = { Text("Tulis pesan...") }
            )
            Spacer(Modifier.width(8.dp))
            Button(
                onClick = {
                    viewModel.sendMessage(input)
                    input = ""
                },
                enabled = !state.isLoading
            ) {
                Text("Send")
            }
        }
    }
}
