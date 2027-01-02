from unittest.mock import MagicMock, AsyncMock
from tests.conftest import TEST_GUILD_ID, TEST_CHANNEL_ID, TEST_USER_ID

def create_mock_guild(guild_id=TEST_GUILD_ID, name="Test Guild"):
    guild = MagicMock()
    guild.id = guild_id
    guild.name = name
    guild.voice_channels = []
    guild.text_channels = []
    guild.me = MagicMock()
    guild.get_channel = MagicMock(return_value=None)
    return guild

def create_mock_voice_channel(channel_id=TEST_CHANNEL_ID, name="Test Voice", guild=None):
    channel = MagicMock()
    channel.id = channel_id
    channel.name = name
    channel.type = MagicMock()
    channel.type.name = "voice"
    channel.guild = guild or create_mock_guild()
    channel.members = []
    return channel

def create_mock_text_channel(channel_id=111222333, name="Test Text", guild=None):
    channel = MagicMock()
    channel.id = channel_id
    channel.name = name
    channel.type = MagicMock()
    channel.type.name = "text"
    channel.guild = guild or create_mock_guild()
    channel.send = AsyncMock()
    channel.permissions_for = MagicMock(return_value=MagicMock(send_messages=True))
    return channel

def create_mock_member(user_id=TEST_USER_ID, name="TestUser", voice_channel=None):
    member = MagicMock()
    member.id = user_id
    member.display_name = name
    member.name = name
    if voice_channel:
        member.voice = MagicMock()
        member.voice.channel = voice_channel
    else:
        member.voice = None
    return member

def create_mock_voice_client(guild_id=TEST_GUILD_ID, channel=None):
    vc = MagicMock()
    vc.guild = MagicMock()
    vc.guild.id = guild_id
    vc.channel = channel or create_mock_voice_channel()
    vc.is_connected = MagicMock(return_value=True)
    vc.is_playing = MagicMock(return_value=False)
    vc.play = MagicMock()
    vc.stop = MagicMock()
    vc.pause = MagicMock()
    vc.resume = MagicMock()
    vc.disconnect = AsyncMock()
    vc.source = None
    return vc


def create_caller_bot(guild_id, user_id, voice_channel_id=None, text_channels=()):
    import discord

    guild = MagicMock(id=guild_id)
    voice_channel = MagicMock(id=voice_channel_id, voice_states={user_id: MagicMock()})
    guild.voice_channels = [voice_channel] if voice_channel_id is not None else []
    guild.stage_channels = []
    channels = {channel.id: channel for channel in text_channels}
    for channel in text_channels:
        channel.guild = guild
        channel.permissions_for = MagicMock(return_value=discord.Permissions(view_channel=True, send_messages=True))
    guild.get_channel_or_thread = MagicMock(side_effect=channels.get)
    guild.fetch_member = AsyncMock(return_value=MagicMock(id=user_id))
    return MagicMock(get_guild=MagicMock(side_effect={guild_id: guild}.get))
